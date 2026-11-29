"""Qwen3-VL language TP over Nano-vLLM's paged FlashAttention backend."""
from copy import copy

import torch
from torch import nn
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLModel, Qwen3VLTextRotaryEmbedding, Qwen3VLVisionModel,
)

from nanovllm.layers.embed_head import ParallelLMHead
from nanovllm.layers.rotary_embedding import apply_rotary_emb
from nanovllm.models.qwen3 import Qwen3ForCausalLM, Qwen3Model


class MultimodalRotary(nn.Module):
    def forward(self, rotation, query, key):
        cos, sin = rotation
        return apply_rotary_emb(query, cos, sin), apply_rotary_emb(key, cos, sin)


class PagedQwen3VL(Qwen3ForCausalLM):
    def __init__(self, config, rank):
        nn.Module.__init__(self)
        text = copy(config.text_config)
        # Existing Qwen3 layers construct a text rotation table. This model
        # replaces it with shared three-axis rotation computed per batch.
        text.max_position_embeddings = 1
        self.model = nn.Module()
        self.model.config = config
        self.model.language_model = Qwen3Model(text)
        self.rotary = Qwen3VLTextRotaryEmbedding(config.text_config)
        rotation = MultimodalRotary()
        for layer in self.model.language_model.layers:
            layer.self_attn.rotary_emb = rotation
        if rank == 0:
            config.vision_config._attn_implementation = "sdpa"
            self.model.visual = Qwen3VLVisionModel(config.vision_config)
        self.lm_head = ParallelLMHead(text.vocab_size, text.hidden_size)
        if text.tie_word_embeddings or config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.language_model.embed_tokens.weight.data

    def encode_image(self, inputs):
        tower = self.model.visual
        return tower(inputs.pixel_values.to(device=tower.device, dtype=tower.dtype),
                     grid_thw=inputs.image_grid_thw.to(tower.device))

    def image_positions(self, inputs):
        return Qwen3VLModel.get_rope_index(self.model, inputs.input_ids, inputs.image_grid_thw)

    def forward(self, input_ids, positions, visual_rows=None, visual=None):
        language = self.model.language_model
        hidden = language.embed_tokens(input_ids)
        if visual is not None:
            hidden.index_copy_(0, visual_rows, visual[0])
        if positions.ndim == 1:
            positions = positions.expand(3, -1)
        cos, sin = self.rotary(hidden, positions[:, None, :])
        head_half = cos.shape[-1] // 2
        rotary = (cos[0, :, None, :head_half], sin[0, :, None, :head_half])
        residual = None
        for i, layer in enumerate(language.layers):
            hidden, residual = layer(rotary, hidden, residual)
            if visual is not None and i + 1 < len(visual):
                hidden.index_add_(0, visual_rows, visual[i + 1])
        hidden, _ = language.norm(hidden, residual)
        return hidden
