"""Optional integration test using real Triton and FlashAttention kernels."""
import importlib.util

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("page_size", [16, 256])
def test_real_paged_chunk_attention_matches_full_attention(fp8, page_size):
    if any(importlib.util.find_spec(name) is None for name in ('triton', 'flash_attn')):
        pytest.skip('Triton/FlashAttention unavailable')
    from nanovllm.layers.attention import Attention
    from nanovllm.utils.context import set_context, reset_context

    torch.manual_seed(17)
    q, k, v = [torch.randn(6, 2, 64, device='cuda', dtype=torch.float16) for _ in range(3)]
    dtype = torch.float8_e4m3fn if fp8 else torch.float16
    ref_k, ref_v = (tensor.to(dtype).to(q.dtype) for tensor in (k, v))
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(0, 1), ref_k.transpose(0, 1), ref_v.transpose(0, 1), is_causal=True).transpose(0, 1)
    attention = Attention(2, 64, 0.125, 2)
    attention.k_cache = torch.zeros(2, page_size, 2, 64, device='cuda', dtype=dtype)
    attention.v_cache = torch.zeros_like(attention.k_cache)
    outputs = []
    try:
        for start, end in [(0, 2), (2, 5), (5, 6)]:
            set_context(True,
                torch.tensor([0, end-start], dtype=torch.int32, device='cuda'),
                torch.tensor([0, end], dtype=torch.int32, device='cuda'),
                end-start, end,
                torch.arange(page_size+start, page_size+end, dtype=torch.int32, device='cuda'),
                None, torch.tensor([[1]], dtype=torch.int32, device='cuda'))
            outputs.append(attention(q[start:end], k[start:end], v[start:end]))
        torch.testing.assert_close(torch.cat(outputs), expected, atol=3e-3, rtol=3e-3)
    finally:
        reset_context()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
@pytest.mark.parametrize("page_size,length", [(256, 321), (16, 27)])
def test_fp8_paged_decode_crosses_pages_and_maps_gqa_heads(page_size, length):
    from nanovllm.layers.fp8_attention import paged_decode

    torch.manual_seed(37)
    q = torch.randn(2, 4, 128, device='cuda', dtype=torch.bfloat16)
    k, v = [torch.randn(4, page_size, 2, 128, device='cuda').to(torch.float8_e4m3fn)
            for _ in range(2)]
    tables = torch.tensor([[2, 0], [3, -1]], device='cuda', dtype=torch.int32)
    short = min(17, page_size)
    lengths = torch.tensor([length, short], device='cuda', dtype=torch.int32)
    output = paged_decode(q, k, v, tables, lengths, 128**-.5)
    wider_tables = torch.nn.functional.pad(tables, (0, 3), value=-1)
    torch.testing.assert_close(paged_decode(q, k, v, wider_tables, lengths, 128**-.5), output)
    for i, (pages, length) in enumerate([([2, 0], length), ([3], short)]):
        keys, values = [cache.float()[pages].flatten(0, 1)[:length].repeat_interleave(2, dim=1)
                        for cache in (k, v)]
        scores = torch.einsum('hd,thd->ht', q[i].float(), keys) * 128**-.5
        expected = torch.einsum('ht,thd->hd', scores.softmax(-1), values)
        torch.testing.assert_close(output[i].float(), expected, atol=3e-3, rtol=5e-3)
