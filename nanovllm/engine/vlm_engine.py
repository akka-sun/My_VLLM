"""Layer-sharded Nano-vLLM VLM reference engine using request-local HF caches."""
from types import SimpleNamespace

import torch
from transformers import AutoConfig, DynamicCache, Qwen3VLForConditionalGeneration


class BatchedDecodeCache(DynamicCache):
    """Pack request KV and append the new row in one allocation per K/V layer."""

    def __init__(self, sequences, lengths):
        super().__init__()
        self.sequences = sequences
        self.lengths = lengths
        self.past_length = max(lengths)

    def get_seq_length(self, layer_idx=0):
        return self.past_length

    def get_mask_sizes(self, cache_position, layer_idx):
        return self.past_length + cache_position.shape[0], 0

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        shape = (*key_states.shape[:-2], self.past_length + 1, key_states.shape[-1])
        keys = key_states.new_empty(shape)
        values = value_states.new_empty(shape)
        for row, (seq, length) in enumerate(zip(self.sequences, self.lengths)):
            layer = seq.cache.layers[layer_idx]
            padding = self.past_length - length
            keys[row, :, :padding].zero_()
            values[row, :, :padding].zero_()
            keys[row, :, padding:-1].copy_(layer.keys[0])
            values[row, :, padding:-1].copy_(layer.values[0])
        keys[:, :, -1:].copy_(key_states)
        values[:, :, -1:].copy_(value_states)
        for row, (seq, length) in enumerate(zip(self.sequences, self.lengths)):
            # Drop old storage one layer at a time to bound the packing workspace.
            layer = seq.cache.layers[layer_idx]
            start = self.past_length - length
            layer.keys = keys[row:row + 1, :, start:]
            layer.values = values[row:row + 1, :, start:]
        return keys, values


def pack_decode_cache(sequences, lengths, device):
    cache = BatchedDecodeCache(sequences, lengths)
    positions = torch.arange(cache.past_length + 1, device=device)
    starts = torch.tensor([cache.past_length - length for length in lengths], device=device)
    return cache, positions[None, :] >= starts[:, None]


class VisualEngine:
    """Request-local HF KV buffers; layer sharding and scheduling are explicit."""

    def __init__(self, path, chunked, devices, *, batch_decode=False):
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        n = config.text_config.num_hidden_layers
        if not 1 <= devices <= min(n, torch.cuda.device_count()):
            raise ValueError("layer sharding requires the requested number of visible CUDA GPUs")
        mapping = {'model.visual': 0, 'model.language_model.embed_tokens': 0,
                   'model.language_model.rotary_emb': 0, 'model.language_model.norm': devices - 1,
                   'lm_head': devices - 1}
        mapping.update({f'model.language_model.layers.{i}': i * devices // n for i in range(n)})
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            path, device_map=mapping, dtype=torch.bfloat16, attn_implementation='sdpa',
            local_files_only=True).eval()
        self.device_map = mapping
        self.base = self.model.model
        self.chunked = chunked
        self.batch_decode = batch_decode
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
        self.active = {}
        self.next_id = 0
        self.scheduler = SimpleNamespace(num_partial_prefills=0, num_preemptions=0)

    @torch.inference_mode()
    def prepare(self, request):
        request = request.to('cuda:0')
        ids = request.input_ids
        mask = ids == self.model.config.image_token_id
        embeds = self.base.language_model.embed_tokens(ids)
        image, stack = self.base.get_image_features(request.pixel_values, request.image_grid_thw)
        embeds[mask] = torch.cat(image).to(embeds)
        positions, offset = self.base.get_rope_index(ids, image_grid_thw=request.image_grid_thw)
        prefix = torch.cat([mask.new_zeros(1, dtype=torch.long), mask[0].cumsum(0)]).tolist()
        return embeds, positions, int(offset.flatten()[0]), mask, stack, prefix

    def add_request(self, prompt, params):
        idx = self.next_id
        self.next_id += 1
        self.active[idx] = SimpleNamespace(prompt=prompt, start=0, prepared=None, cache=None, count=0,
                                           max_tokens=params.max_tokens,
                                           ignore_eos=getattr(params, 'ignore_eos', True), last=None)
        return idx

    def is_finished(self):
        return not self.active

    def emit(self, idx, seq, last, token):
        seq.last = last
        seq.count += 1
        finished = seq.count == seq.max_tokens or (not seq.ignore_eos and token in self.eos_ids)
        if finished:
            del self.active[idx]
        return dict(seq_id=idx, token_ids=[token], finished=finished)

    def decode_batch(self, ready):
        sequences = [seq for _, seq in ready]
        lengths = [len(seq.prompt) + seq.count - 1 for seq in sequences]
        device = sequences[0].last.device
        tokens = torch.cat([seq.last for seq in sequences], dim=0)
        position_ids = torch.tensor([length + seq.offset for seq, length in zip(sequences, lengths)],
                                    dtype=torch.long, device=device).view(1, -1, 1).expand(3, -1, -1)
        cache, mask = pack_decode_cache(sequences, lengths, device)
        result = self.base.language_model(input_ids=tokens, position_ids=position_ids,
                                          attention_mask=mask, past_key_values=cache, use_cache=True)
        last = self.model.lm_head(result.last_hidden_state[:, -1:]).argmax(-1).to(device)
        return [self.emit(idx, seq, last[row:row + 1], token)
                for row, ((idx, seq), token) in enumerate(zip(ready, last.flatten().tolist()))]

    @torch.inference_mode()
    def step(self, stream=True):
        events = []
        ready = []
        budget = 2048
        prefill = decode = 0
        for idx, seq in tuple(self.active.items()):
            pending = len(seq.prompt) - seq.start
            if pending:
                if ready:
                    events.extend(self.decode_batch(ready))
                    ready.clear()
                if not self.chunked and pending > budget:
                    break
                n = min(pending, budget, 256 if self.chunked and len(self.active) > 1 else pending)
                if seq.prepared is None:
                    seq.prepared = self.prepare(seq.prompt.inputs)
                embeds, positions, offset, mask, stack, prefix = seq.prepared
                start, end = seq.start, seq.start+n
                visual = mask[:, start:end]
                features = [h[prefix[start]:prefix[end]] for h in stack] if prefix[end] > prefix[start] else None
                result = self.base.language_model(
                    inputs_embeds=embeds[:, start:end], position_ids=positions[:, :, start:end],
                    past_key_values=seq.cache, use_cache=True,
                    visual_pos_masks=visual if features else None, deepstack_visual_embeds=features)
                seq.start = end
                budget -= n
                prefill += n
                seq.cache = result.past_key_values
                if end < len(seq.prompt):
                    self.scheduler.num_partial_prefills += 1
                    if not budget:
                        break
                    continue
                seq.offset = offset
                seq.prepared = None
            elif self.batch_decode:
                ready.append((idx, seq))
                budget -= 1
                decode += 1
                if not budget:
                    break
                continue
            else:
                if not budget:
                    break
                pos = len(seq.prompt)+seq.count-1+seq.offset
                positions = torch.full((3, 1, 1), pos, dtype=torch.long, device='cuda:0')
                result = self.base.language_model(input_ids=seq.last, position_ids=positions,
                                                  past_key_values=seq.cache, use_cache=True)
                seq.cache = result.past_key_values
                budget -= 1
                decode += 1
            last = self.model.lm_head(result.last_hidden_state[:, -1:]).argmax(-1).to('cuda:0')
            events.append(self.emit(idx, seq, last, last.item()))
            if not budget:
                break
        if ready:
            events.extend(self.decode_batch(ready))
        return events, prefill or -decode


class Prompt:
    def __init__(self, inputs):
        self.inputs = inputs

    def __len__(self):
        return self.inputs.input_ids.shape[1]
