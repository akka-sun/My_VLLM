import pickle
from collections import OrderedDict
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        torch.cuda.set_device(rank)
        dist.init_process_group("nccl", f"tcp://127.0.0.1:{config.distributed_port}", world_size=self.world_size, rank=rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        self.is_visual = hf_config.model_type == "qwen3_vl"
        if self.is_visual:
            from nanovllm.models.qwen3_vl_paged import PagedQwen3VL
            self.model = PagedQwen3VL(hf_config, rank, vision_tensor_parallel=config.vision_tensor_parallel)
            self.visual_encoder_cache = OrderedDict()
            self.reset_vision_stats()
            self.visual_requests = {}
            self.pending_visual_inputs = {}
            load_model(self.model, config.model,
                       skip_prefix="model.visual." if rank and not config.vision_tensor_parallel else None)
            self.model.eval()
        else:
            self.model = Qwen3ForCausalLM(hf_config, quantization=config.quantization)
            load_model(self.model, config.model)
        self.sampler = Sampler()
        self.drafter = None
        self.draft_cache_reserve = 0
        if config.speculative_config:
            from nanovllm.engine.drafters import create_drafter, IndependentDrafter
            self.drafter = create_drafter(config, self.model)
            if isinstance(self.drafter, IndependentDrafter):
                dc = self.drafter.model.config
                dim = getattr(dc, 'head_dim', dc.hidden_size // dc.num_attention_heads)
                self.draft_cache_reserve = (2 * dc.num_hidden_layers * dc.num_key_value_heads
                    * dim * config.max_num_seqs * config.max_model_len * hf_config.dtype.itemsize)
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name=f"nanovllm-{config.distributed_port}", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name=f"nanovllm-{config.distributed_port}")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        self.close_pinned_kv_slots()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        if self.drafter is not None:
            # Profile draft workspace before spending the remaining memory on
            # target KV. Independent first-use prefill can span the full prefix.
            from nanovllm.engine.drafters import IndependentDrafter
            with torch.inference_mode():
                if isinstance(self.drafter, IndependentDrafter):
                    output = self.drafter.model(
                        input_ids=torch.zeros((1, max_model_len), dtype=torch.long),
                        use_cache=True, logits_to_keep=1)
                    del output
                else:
                    c = self.drafter.model.config
                    count = min(self.config.speculative_config['num_speculative_tokens'], max_model_len - 1)
                    query_count = count + (not c.get('sample_from_anchor', True))
                    context_length = max_model_len - query_count
                    ids = torch.full((query_count,), c['mask_token_id'], dtype=torch.long)
                    hidden = self.drafter.model.block(
                        torch.zeros_like(self.drafter.context[0, :context_length]), ids, context_length)
                    logits = self.drafter.model.lm_head(hidden)
                    del hidden, logits
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config.text_config if self.is_visual else config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        layers = [module for module in self.model.modules()
                  if hasattr(module, "k_cache") and hasattr(module, "v_cache")]
        if len(layers) != hf_config.num_hidden_layers:
            raise ValueError("Attention layer count does not match checkpoint")
        int8_ids = set()
        if config.kv_cache_dtype == "int8-reference":
            int8_ids = set(range(len(layers)) if config.kv_int8_layers is None else config.kv_int8_layers)
        float_ids = [i for i in range(len(layers)) if i not in int8_ids]
        cache_dtype = torch.float8_e4m3fn if config.kv_cache_dtype == "fp8" else hf_config.dtype
        vector_bytes = len(float_ids) * head_dim * cache_dtype.itemsize + len(int8_ids) * (head_dim + 4)
        block_bytes = 2 * self.block_size * num_kv_heads * vector_bytes
        # The temporary floating workspace is reused by successive layers.
        workspace = (config.max_num_seqs * config.max_model_len * num_kv_heads
                     * (2 * head_dim * 12 + 32)) if int8_ids else 0
        capacity = int(total * config.gpu_memory_utilization - used - peak + current
                       - self.draft_cache_reserve - workspace) // block_bytes
        if self.is_visual and self.world_size > 1:
            # Rank 0 also holds the vision tower. All ranks must share the
            # smallest capacity because their block tables use identical IDs.
            slots = torch.tensor(capacity, dtype=torch.int32, device="cuda")
            dist.all_reduce(slots, op=dist.ReduceOp.MIN)
            capacity = slots.item()
        config.num_kvcache_blocks = min(capacity, config.kv_cache_max_blocks or capacity)
        if config.num_kvcache_blocks <= 0:
            raise ValueError('No memory remains for target KV; reduce max_num_seqs/max_model_len or draft model size')
        self.kv_bytes_per_block = block_bytes
        self.kv_workspace_budget_bytes = workspace
        page_shape = (config.num_kvcache_blocks, self.block_size, num_kv_heads)
        if float_ids:
            cache = torch.empty(2, len(float_ids), *page_shape, head_dim, dtype=cache_dtype)
            for index, layer_id in enumerate(float_ids):
                layers[layer_id].k_cache = cache[0, index]
                layers[layer_id].v_cache = cache[1, index]
        if int8_ids:
            cache = torch.empty(2, len(int8_ids), *page_shape, head_dim, dtype=torch.int8)
            scales = torch.empty(2, len(int8_ids), *page_shape, 1, dtype=torch.float32)
            for index, layer_id in enumerate(sorted(int8_ids)):
                layers[layer_id].k_cache = cache[0, index]
                layers[layer_id].v_cache = cache[1, index]
                layers[layer_id].k_scale = scales[0, index]
                layers[layer_id].v_scale = scales[1, index]

    def open_pinned_kv_slots(self, paths, capacity):
        import ctypes
        import mmap

        self.pinned_kv_slots = {}
        try:
            for path in paths:
                filename = f"{path}.{self.rank}" if self.world_size > 1 else path
                with open(filename, "r+b") as fd:
                    mapping = mmap.mmap(fd.fileno(), capacity)
                pointer = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
                try:
                    torch.cuda.check_error(torch.cuda.cudart().cudaHostRegister(pointer, capacity, 1))
                except Exception:
                    mapping.close()
                    raise
                tensor = torch.frombuffer(mapping, dtype=torch.uint8)
                self.pinned_kv_slots[path] = (mapping, pointer, tensor)
                if not tensor.is_pinned():
                    raise RuntimeError("CUDA did not recognize the registered host slot")
        except Exception:
            self.close_pinned_kv_slots(sync=False)
            raise
        if self.world_size > 1:
            dist.barrier(device_ids=[self.rank])

    def transfer_pinned_pages(self, pages, path, export, source_plan=None):
        self.transfer_float_pages(pages, path, export, False, source_plan, pinned=True)

    def close_pinned_kv_slots(self, *, sync=True):
        slots = getattr(self, "pinned_kv_slots", {})
        opened = bool(slots)
        while slots:
            _, (mapping, pointer, tensor) = slots.popitem()
            del tensor
            torch.cuda.check_error(torch.cuda.cudart().cudaHostUnregister(pointer))
            mapping.close()
        if sync and opened and self.world_size > 1:
            dist.barrier(device_ids=[self.rank])

    @torch.inference_mode()
    def transfer_float_pages(self, pages, path, export, packed, source_plan=None, *, pinned=False):
        """Transfer one TP rank's KV page bytes through a shared host file."""
        if self.config.kv_cache_dtype == "int8-reference":
            raise ValueError("PD benchmark does not support INT8 scale sidecars")
        layers = [module for module in self.model.modules() if hasattr(module, "k_cache")]
        count, spans = source_plan if source_plan else (len(pages), [(0, len(pages))])
        device = layers[0].k_cache.device
        dtype = torch.uint8 if self.config.kv_cache_dtype == "fp8" else layers[0].k_cache.dtype
        shape = (len(layers), 2, count, *layers[0].k_cache.shape[1:])
        from math import prod
        if pinned:
            host_storage = self.pinned_kv_slots[path][2].view(dtype)
            if prod(shape) > host_storage.numel():
                raise ValueError("KV transfer exceeds slot capacity")
            host = host_storage[:prod(shape)].view(shape)
        else:
            host = torch.from_file(f"{path}.{self.rank}", shared=True, size=prod(shape),
                                   dtype=dtype, device="cpu").view(shape)
        indices = torch.tensor(pages, device=device)
        if packed:
            # Stage all layers as one pinned DMA operation, then publish the host file.
            if export:
                bundle = torch.stack([torch.stack((layer.k_cache.view(dtype).index_select(0, indices),
                                                    layer.v_cache.view(dtype).index_select(0, indices))) for layer in layers])
                pinned = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
                pinned.copy_(bundle, non_blocking=True)
                torch.cuda.synchronize(device)
                host.copy_(pinned)
            else:
                bundle = host.pin_memory().to(device, non_blocking=True)
                for layer, pair in zip(layers, bundle):
                    layer.k_cache.view(dtype).index_copy_(0, indices, pair[0])
                    layer.v_cache.view(dtype).index_copy_(0, indices, pair[1])
        else:
            for i, layer in enumerate(layers):
                for kv, cache in enumerate((layer.k_cache, layer.v_cache)):
                    cache = cache.view(dtype)
                    if export:
                        host[i, kv].copy_(cache.index_select(0, indices), non_blocking=pinned)
                    else:
                        cursor = 0
                        for start, stop in spans:
                            end = cursor + stop - start
                            device_pages = host[i, kv, start:stop].to(device, non_blocking=pinned)
                            cache.index_copy_(0, indices[cursor:end], device_pages)
                            cursor = end
        torch.cuda.synchronize(device)
        # Ack all ranks before the coordinator permits a consumer or unlinks.
        if self.world_size > 1:
            dist.barrier(device_ids=[self.rank])

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            # TP decode workers only hold last_token. A mixed batch still uses
            # the varlen path, with one query for each decode sequence.
            input_ids.extend(seq[start:end] if seq.token_ids else [seq.last_token])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(seq.block_table[-1] * self.block_size + (len(seq) - 1) % self.block_size)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        # Keep the original no-sort fast path when the whole batch disables filters.
        top_ks = None
        top_ps = None
        if any(seq.top_k > 0 for seq in seqs):
            # Arbitrarily large Python integers still mean "keep the vocabulary".
            values = [min(seq.top_k, torch.iinfo(torch.int64).max) for seq in seqs]
            top_ks = torch.tensor(values, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        if any(seq.top_p < 1 for seq in seqs):
            top_ps = torch.tensor([seq.top_p for seq in seqs], dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures, top_ks, top_ps

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    @torch.inference_mode()
    def prepare_visual_request(self, request_id, axes, indices, offset):
        features = []
        if self.rank == 0:
            image, deepstack = self.model.encode_image(self.pending_visual_inputs.pop(request_id))
            features = [image, *deepstack]
        if self.world_size > 1:
            levels = len(self.config.hf_config.vision_config.deepstack_visual_indexes) + 1
            shape = (levels, len(indices), self.config.hf_config.text_config.hidden_size)
            packed = (torch.stack(features) if self.rank == 0 else
                      torch.empty(shape, device="cuda", dtype=self.config.hf_config.dtype))
            dist.broadcast(packed, src=0)
            features = packed.unbind(0)
        self.visual_requests[request_id] = (axes, indices, offset, features)

    def reset_vision_stats(self):
        self.vision_batches = 0
        self.vision_encoded = 0
        self.vision_cache_hits = 0
        self.vision_events = []

    def vision_stats(self):
        torch.cuda.synchronize()
        return dict(vision_batches=self.vision_batches, vision_encoded_requests=self.vision_encoded,
                    vision_cache_hits=self.vision_cache_hits,
                    vision_seconds=sum(start.elapsed_time(end) for start, end in self.vision_events) / 1000)

    def prepare_tp_images(self, new_visual):
        pending = {}
        cache = self.visual_encoder_cache
        for entry in new_visual:
            request_id, axes, indices, offset, key, grid, shape = entry
            if key not in cache and key not in pending:
                pending[key] = (request_id, indices, grid, shape)
            else:
                self.vision_cache_hits += 1
        features = {}
        if pending:
            # All ranks use the same grouping and order. Only processed pixels
            # cross the rank boundary; the visual tower runs as one TP batch.
            request_ids, indices, grids, shapes = zip(*pending.values())
            grid = [item for group in grids for item in group]
            size = (sum(shape[0] for shape in shapes), *shapes[0][1:])
            dtype = self.config.hf_config.dtype
            if self.rank == 0:
                pixels = torch.cat([self.pending_visual_inputs[i].pixel_values for i in request_ids])
                pixels = pixels.to(device="cuda", dtype=dtype)
            else:
                pixels = torch.empty(size, device="cuda", dtype=dtype)
            if self.world_size > 1:
                dist.broadcast(pixels, src=0)
            tower = self.model.model.visual
            image, deepstack = tower(pixels, grid_thw=torch.tensor(grid, device="cuda"),
                                     max_seqlen=max(h * w for _, h, w in grid))
            lengths = [len(rows) for rows in indices]
            features.update(zip(pending, zip(*(item.split(lengths) for item in (image, *deepstack)))))
            self.vision_batches += 1
            self.vision_encoded += len(pending)
        # Resolve every request before eviction, including a same-step hit.
        for request_id, axes, indices, offset, key, _, _ in new_visual:
            if self.rank == 0:
                self.pending_visual_inputs.pop(request_id)
            if key in features:
                cache[key] = features[key]
            cache.move_to_end(key)
            self.visual_requests[request_id] = (axes, indices, offset, cache[key])
        while len(cache) > 16:
            cache.popitem(last=False)

    def prepare_visual_requests(self, new_visual):
        if not new_visual:
            return
        if self.rank == 0:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
        if self.config.vision_tensor_parallel:
            self.prepare_tp_images(new_visual)
        else:
            for request in new_visual:
                self.prepare_visual_request(*request)
                self.vision_batches += 1
                self.vision_encoded += 1
        if self.rank == 0:
            end.record()
            self.vision_events.append((start, end))

    def prepare_visual_batch(self, seqs, visual_ids):
        from nanovllm.models.qwen3_vl import scheduled_visual_slice

        axes = [[], [], []]
        rows, slices = [], []
        cursor = 0
        for seq, request_id in zip(seqs, visual_ids):
            start = seq.num_cached_tokens
            end = start + seq.num_scheduled_tokens
            if request_id not in self.visual_requests:
                positions = [list(range(start, end))] * 3
            else:
                prompt_positions, indices, offset, features = self.visual_requests[request_id]
                positions, first, last, destinations = scheduled_visual_slice(
                    prompt_positions, indices, offset, start, end, cursor)
                if destinations:
                    rows.extend(destinations)
                    slices.append(tuple(feature[first:last] for feature in features))
            for target, values in zip(axes, positions):
                target.extend(values)
            cursor += end - start
        positions = torch.tensor(axes, dtype=torch.long, device="cuda")
        indices = torch.tensor(rows, dtype=torch.long, device="cuda") if rows else None
        features = [torch.cat(parts) for parts in zip(*slices)] if slices else None
        return positions, indices, features

    @torch.inference_mode()
    def run(self, seqs: list[Sequence], is_prefill: bool, visual_ids=None, released=(),
            new_visual=(), restored_positions=None) -> list[int]:
        if getattr(self, 'drafter', None) is not None and all(seq.block_table for seq in seqs):
            from nanovllm.engine.speculative_runner import run_speculative
            return run_speculative(self, seqs)
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        sampling_tensors = self.prepare_sample(seqs) if self.rank == 0 else None
        if visual_ids is None:
            logits = self.run_model(input_ids, positions, is_prefill)
        else:
            for request_id in released:
                self.visual_requests.pop(request_id, None)
            for request_id, offset in (restored_positions or {}).items():
                self.visual_requests[request_id] = ([[], [], []], [], offset, ())
            self.prepare_visual_requests(new_visual)
            positions, rows, features = self.prepare_visual_batch(seqs, visual_ids)
            logits = self.model.compute_logits(self.model(input_ids, positions, rows, features))
        token_ids = self.sampler(logits, *sampling_tensors).tolist() if self.rank == 0 else None
        if getattr(self, 'drafter', None) is not None:
            self.model.model.aux_hidden_states = None
        reset_context()
        return token_ids

    def retain_requests(self, seq_ids):
        if self.drafter is not None:
            self.drafter.retain(set(seq_ids))

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
