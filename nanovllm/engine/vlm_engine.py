"""Layer-sharded Nano-vLLM VLM reference engine using request-local HF caches."""
from types import SimpleNamespace

import torch
from transformers import AutoConfig, Qwen3VLForConditionalGeneration


class VisualEngine:
    """Request-local HF KV buffers; layer sharding and scheduling are explicit."""

    def __init__(self, path, chunked, devices):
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

    @torch.inference_mode()
    def step(self, stream=True):
        events = []
        budget = 2048
        prefill = decode = 0
        for idx, seq in tuple(self.active.items()):
            pending = len(seq.prompt) - seq.start
            if pending:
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
            seq.last = self.model.lm_head(result.last_hidden_state[:, -1:]).argmax(-1).to('cuda:0')
            seq.count += 1
            token = seq.last.item()
            finished = seq.count == seq.max_tokens or (not seq.ignore_eos and token in self.eos_ids)
            events.append(dict(seq_id=idx, token_ids=[token], finished=finished))
            if finished:
                del self.active[idx]
            if not budget:
                break
        return events, prefill or -decode


class Prompt:
    def __init__(self, inputs):
        self.inputs = inputs

    def __len__(self):
        return self.inputs.input_ids.shape[1]
