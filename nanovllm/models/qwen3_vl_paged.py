"""Qwen3-VL language TP over Nano-vLLM's paged FlashAttention backend."""
from copy import copy

import torch
from flash_attn import flash_attn_varlen_func
from torch import nn
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLModel, Qwen3VLTextRotaryEmbedding, Qwen3VLVisionModel, apply_rotary_pos_emb_vision,
)

from nanovllm.layers.embed_head import ParallelLMHead
from nanovllm.layers.linear import ColumnParallelLinear, QKVParallelLinear, RowParallelLinear
from nanovllm.layers.rotary_embedding import apply_rotary_emb
from nanovllm.models.qwen3 import Qwen3ForCausalLM, Qwen3Model


class MultimodalRotary(nn.Module):
    def forward(self, rotation, query, key):
        cos, sin = rotation
        return apply_rotary_emb(query, cos, sin), apply_rotary_emb(key, cos, sin)


class VisionQKV(QKVParallelLinear):
    def weight_loader(self, param, loaded_weight):
        for projection, weight in zip(("q", "k", "v"), loaded_weight.chunk(3, dim=0)):
            super().weight_loader(param, weight, projection)


class VisionTPAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.head_dim = dim // heads
        self.qkv = VisionQKV(dim, self.head_dim, heads, bias=True)
        self.proj = RowParallelLinear(dim, dim, bias=True)

    def forward(self, hidden_states, cu_seqlens, position_embeddings, max_seqlen, **kwargs):
        q, k, v = self.qkv(hidden_states).reshape(
            -1, 3, self.qkv.num_heads, self.head_dim,
        ).unbind(dim=1)
        q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
        output = flash_attn_varlen_func(
            q.contiguous(), k.contiguous(), v.contiguous(), cu_seqlens, cu_seqlens,
            max_seqlen, max_seqlen, causal=False,
        )
        return self.proj(output.flatten(1))


def build_vision_tower(config, tensor_parallel):
    config._attn_implementation = "sdpa"
    tower = Qwen3VLVisionModel(config)
    if tensor_parallel:
        for block in tower.blocks:
            block.attn = VisionTPAttention(config.hidden_size, config.num_heads)
        for mlp in [*(block.mlp for block in tower.blocks), tower.merger, *tower.deepstack_merger_list]:
            first, second = mlp.linear_fc1, mlp.linear_fc2
            mlp.linear_fc1 = ColumnParallelLinear(first.in_features, first.out_features, bias=True)
            mlp.linear_fc2 = RowParallelLinear(second.in_features, second.out_features, bias=True)
    return tower


class PagedQwen3VL(Qwen3ForCausalLM):
    def __init__(self, config, rank, *, vision_tensor_parallel=False):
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
        if rank == 0 or vision_tensor_parallel:
            self.model.visual = build_vision_tower(config.vision_config, vision_tensor_parallel)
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
