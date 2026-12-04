"""Qwen3-VL front end for the native Nano-vLLM scheduler and model runner."""
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.models.qwen3_vl import visual_input_key


class PagedVisualEngine(LLMEngine):
    def __init__(self, model, **kwargs):
        super().__init__(model, **kwargs)
        self._visual = {}
        self._released = []
        self._restored_positions = {}
        self._vocab_size = len(self.tokenizer)

    def add_request(self, prompt, params, *, priority=0):
        inputs = prompt.inputs
        ids = inputs.input_ids[0].tolist()
        axes, offset = self.model_runner.model.image_positions(inputs)
        image_token = self.config.hf_config.image_token_id
        indices = [i for i, token in enumerate(ids) if token == image_token]
        if not indices:
            raise ValueError("visual prompt requires image placeholders")
        grid_tokens = inputs.image_grid_thw.prod(-1).sum().item()
        merge = self.config.hf_config.vision_config.spatial_merge_size
        if grid_tokens != len(indices) * merge**2:
            raise ValueError("visual features do not match image placeholders")
        encoding = ()
        if self.config.vision_tensor_parallel:
            pixels = inputs.pixel_values
            grid = inputs.image_grid_thw.tolist()
            if grid_tokens != pixels.shape[0]:
                raise ValueError("image grid does not match the pixel patch count")
            encoding = (visual_input_key(pixels, grid), grid, tuple(pixels.shape))
        vision_start = self.config.hf_config.vision_start_token_id
        prefix_limit = ids.index(vision_start) if vision_start in ids else 0
        image_key = None
        if self.scheduler.block_manager.enable_prefix_caching:
            key = encoding[0] if encoding else visual_input_key(inputs.pixel_values, inputs.image_grid_thw.tolist())
            image_key = (prefix_limit, bytes.fromhex(key))
        request_id = super().add_request(
            ids, params, priority=priority, prefix_cache_limit=None if image_key else prefix_limit,
            prefix_image_key=image_key,
        )
        self.model_runner.pending_visual_inputs[request_id] = inputs
        self._visual[request_id] = (axes[:, 0].tolist(), indices, int(offset.item()), *encoding)
        return request_id

    def abort_request(self, seq_id):
        if self.scheduler.abort(seq_id):
            self._release(seq_id)
            return True
        return False

    def _release(self, request_id):
        if self._restored_positions.pop(request_id, None) is not None:
            return
        if self._visual.pop(request_id, None) is not None:
            self.model_runner.pending_visual_inputs.pop(request_id, None)
        else:
            self._released.append(request_id)

    def restore_decode_position(self, seq_id, offset):
        """Register continuation M-RoPE after importing an existing prompt KV."""
        self._restored_positions[seq_id] = offset

    def run_scheduled(self, seqs, is_prefill):
        new_requests = [(seq.seq_id, *self._visual.pop(seq.seq_id))
                        for seq in seqs if seq.seq_id in self._visual]
        tokens = self.model_runner.call("run", seqs, is_prefill,
                                        [seq.seq_id for seq in seqs], self._released, new_requests,
                                        self._restored_positions)
        self._released = []
        self._restored_positions.clear()
        return tokens

    def step(self, stream=False):
        outputs, tokens = super().step(stream=stream)
        if stream:
            for output in outputs:
                if output["finished"]:
                    self._release(output["seq_id"])
        else:
            for request_id, _ in outputs:
                self._release(request_id)
        return outputs, tokens
