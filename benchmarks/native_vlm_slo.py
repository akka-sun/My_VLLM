"""Nano-vLLM step-level VLM experiment over a layer-sharded Qwen3-VL adapter."""
import argparse
import gc
import hashlib
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
from transformers import AutoProcessor

from benchmarks.native_slo import compact_rows, measure
from benchmarks.shared_prefix import add_options, read_system_prompt, system_messages
from nanovllm.engine.vlm_engine import Prompt, VisualEngine


def load_prompts(model, dataset, count_requested, system_prompt=""):
    import pyarrow.parquet as pq

    proc = AutoProcessor.from_pretrained(model, local_files_only=True)
    picks = []
    for batch in pq.ParquetFile(dataset).iter_batches(batch_size=12, columns=['image', 'question']):
        for row in batch.to_pylist():
            raw = row['image']['bytes']
            with Image.open(BytesIO(raw)) as image:
                messages = [{'role': 'user', 'content': [{'type': 'image', 'image': image.convert('RGB')},
                                                        {'type': 'text', 'text': row['question']}]}]
                inputs = proc.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                  return_dict=True, return_tensors='pt')
                count = inputs.input_ids.shape[1]
                if 64 <= count <= 1900:
                    if system_prompt:
                        inputs = proc.apply_chat_template(
                            system_messages(system_prompt, visual=True) + messages, tokenize=True,
                            add_generation_prompt=True, return_dict=True, return_tensors='pt')
                    digest = hashlib.sha256(raw + row['question'].encode() + system_prompt.encode()).hexdigest()
                    picks.append((Prompt(inputs), digest))
            if len(picks) == count_requested:
                break
        if len(picks) == count_requested:
            break
    assert len(picks) == count_requested
    return picks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', type=int, default=4)
    parser.add_argument('--requests', type=int, default=12)
    parser.add_argument('--concurrency', type=int, default=4)
    parser.add_argument('--output-tokens', type=int, default=512)
    parser.add_argument('--stop-on-eos', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--backend', choices=('layer-sharded', 'paged-tp'), default='layer-sharded')
    parser.add_argument('--vision-tp', action='store_true', help='Batch images and shard visual projections across TP ranks')
    parser.add_argument('--port', type=int, default=24786)
    parser.add_argument('--batch-decode', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--chunked', choices=('both', 'on', 'off'), default='both')
    add_options(parser)
    parser.add_argument("--kv-blocks", type=int)
    args = parser.parse_args()
    if args.kv_blocks is None:
        args.kv_blocks = 1024 * 256 // max(1, args.kv_page_size)
    system_prompt = read_system_prompt(args)
    if (args.prefix_caching or args.kv_dtype != "auto") and args.backend != "paged-tp":
        parser.error("prefix caching and FP8 require paged-tp")
    warmup_count = 2 if args.backend == 'paged-tp' else 0
    candidates = load_prompts(args.model, args.dataset, args.requests + warmup_count, system_prompt)
    picks = candidates[:args.requests]
    prompts = [p for p, _ in picks]
    warmup_prompts = [p for p, _ in (candidates[args.requests:] if warmup_count else picks[:2])]
    if args.vision_tp and args.backend != 'paged-tp':
        parser.error('vision-tp requires the paged-tp backend')
    if args.backend == 'paged-tp' and args.batch_decode:
        parser.error('paged-tp already runs batched Decode')
    chunk_modes = (False, True) if args.chunked == 'both' else (args.chunked == 'on',)
    reference = None
    if args.backend == 'layer-sharded':
        reference = VisualEngine(args.model, False, args.gpus, batch_decode=args.batch_decode)
    for chunked in chunk_modes:
        if reference is None:
            from nanovllm.engine.paged_vlm_engine import PagedVisualEngine
            from nanovllm.sampling_params import SamplingParams

            engine = PagedVisualEngine(
                args.model, tensor_parallel_size=args.gpus, max_num_seqs=args.concurrency,
                max_model_len=max(2048, max(len(p) for p, _ in candidates) + args.output_tokens) if system_prompt else 2048, max_num_batched_tokens=2048, long_prefill_token_threshold=256,
                enable_chunked_prefill=chunked, enforce_eager=True, distributed_port=args.port,
                gpu_memory_utilization=.76, kvcache_block_size=args.kv_page_size, kv_cache_max_blocks=args.kv_blocks, kv_cache_dtype=args.kv_dtype, vision_tensor_parallel=args.vision_tp,
            )
            engine.scheduler.block_manager.enable_prefix_caching = False
            warmup = SamplingParams(temperature=0, max_tokens=3, ignore_eos=True)
            params = SamplingParams(temperature=0, max_tokens=args.output_tokens,
                                    ignore_eos=not args.stop_on_eos)
            backend = 'triton_decode_flash_attn_prefill' if args.kv_dtype == 'fp8' or args.kv_page_size == 16 else 'flash_attn'
            metadata = dict(tp=args.gpus, attention_backend=backend, vision_attention_backend='flash_attn' if args.vision_tp else 'sdpa',
                            vision_tp=args.gpus if args.vision_tp else 1, kv_block_size=engine.config.kvcache_block_size,
                            kv_blocks=engine.config.num_kvcache_blocks, prefix_caching=args.prefix_caching, kv_dtype=args.kv_dtype,
                            kv_page_bytes=engine.model_runner.kv_bytes_per_block,
                            max_num_batched_tokens=engine.config.max_num_batched_tokens,
                            long_prefill_token_threshold=engine.config.long_prefill_token_threshold,
                            enforce_eager=True)
        else:
            engine = reference
            engine.chunked = chunked
            warmup = SimpleNamespace(max_tokens=3)
            params = SimpleNamespace(max_tokens=args.output_tokens, ignore_eos=not args.stop_on_eos)
            metadata = dict(device_map=engine.device_map)
        try:
            measure(engine, warmup_prompts, warmup, 2)
            engine.scheduler.num_partial_prefills = 0
            if reference is None:
                engine.scheduler.block_manager.enable_prefix_caching = args.prefix_caching
                engine.model_runner.reset_vision_stats()
            data = measure(engine, prompts, params, args.concurrency)
            if reference is None:
                data.update(engine.model_runner.vision_stats())
        finally:
            if reference is None:
                engine.exit()
                if len(chunk_modes) > 1:
                    import torch
                    del engine
                    gc.collect()
                    torch.cuda.empty_cache()
        data.update(chunked=chunked, backend=args.backend, batch_decode=args.batch_decode or reference is None,
                    model=args.model, dataset=str(args.dataset),
                    workload_sha256=hashlib.sha256(''.join(x for _, x in picks).encode()).hexdigest(),
                    concurrency=args.concurrency, **metadata)
        target = args.output.with_name(f'{args.output.stem}-{"on" if chunked else "off"}.json')
        if len(prompts) >= 64:
            compact_rows(data)
        target.write_text(json.dumps(data, indent=2)+'\n')
        print({k: v for k, v in data.items() if k not in ('rows', 'tpot_ms', 'device_map')}, flush=True)



if __name__ == '__main__':
    main()
