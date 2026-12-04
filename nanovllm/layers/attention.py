import torch
from torch import nn
import triton
import triton.language as tl

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from nanovllm.utils.context import get_context
from nanovllm.layers.kv_quantization import packed_cache_slots, read_int8_cache, write_int8_cache


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1: return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)
    if k_cache_ptr.dtype.element_ty == tl.float8e4nv:
        key = tl.clamp(key.to(tl.float32), -448., 448.)
        value = tl.clamp(value.to(tl.float32), -448., 448.)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])
        self.k_scale = self.v_scale = None

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if self.k_scale is not None:
            slots = context.slot_mapping.long()
            write_int8_cache(k, k_cache, self.k_scale, slots)
            write_int8_cache(v, v_cache, self.v_scale, slots)
            if context.block_tables is not None:
                if context.packed_kv_slots is None:
                    if not context.is_prefill:
                        lengths = context.context_lens
                        context.cu_seqlens_q = torch.arange(q.size(0) + 1, device=q.device, dtype=torch.int32)
                        context.cu_seqlens_k = torch.cat((lengths.new_zeros(1), lengths.cumsum(0, dtype=torch.int32)))
                        context.max_seqlen_q = 1
                        context.max_seqlen_k = int(lengths.max())
                    context.packed_kv_slots = packed_cache_slots(
                        context.block_tables, context.cu_seqlens_k, k_cache.shape[1], int(context.cu_seqlens_k[-1]))
                slots = context.packed_kv_slots
                k = read_int8_cache(k_cache, self.k_scale, slots, q.dtype)
                v = read_int8_cache(v_cache, self.v_scale, slots, q.dtype)
            return flash_attn_varlen_func(
                q, k, v, context.cu_seqlens_q, context.cu_seqlens_k,
                context.max_seqlen_q, context.max_seqlen_k, softmax_scale=self.scale, causal=True)
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        fp8 = k_cache.dtype == torch.float8_e4m3fn
        if k_cache.numel() and (fp8 or k_cache.size(1) == 16):
            if not context.is_prefill:
                from nanovllm.layers.fp8_attention import paged_decode

                return paged_decode(q, k_cache, v_cache, context.block_tables, context.context_lens, self.scale)
            if context.block_tables is not None:
                if context.packed_kv_slots is None:
                    context.packed_kv_slots = packed_cache_slots(
                        context.block_tables, context.cu_seqlens_k, k_cache.size(1),
                        int(context.cu_seqlens_k[-1]))
                slots = context.packed_kv_slots
                if not fp8:
                    k, v = (cache.flatten(0, 1).index_select(0, slots) for cache in (k_cache, v_cache))
                else:
                    k, v = (cache.view(torch.uint8).flatten(0, 1).index_select(0, slots)
                        .view(torch.float8_e4m3fn).to(q.dtype) for cache in (k_cache, v_cache))
            elif fp8:
                k, v = (x.clamp(-448, 448).to(torch.float8_e4m3fn).to(q.dtype) for x in (k, v))
            return flash_attn_varlen_func(
                q, k, v, context.cu_seqlens_q, context.cu_seqlens_k,
                context.max_seqlen_q, context.max_seqlen_k, softmax_scale=self.scale, causal=True)
        if context.is_prefill:
            if context.block_tables is not None:
                # Chunked/mixed batches query only new tokens but attend to
                # their entire paged prefix. FlashAttention's bottom-right
                # causal mask aligns Q with the suffix of the longer K/V.
                k, v = k_cache, v_cache
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=context.block_tables)
        else:    # decode
            o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                        cache_seqlens=context.context_lens, block_table=context.block_tables, 
                                        softmax_scale=self.scale, causal=True)
        return o
