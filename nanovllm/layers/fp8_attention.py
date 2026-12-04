"""BF16 and E4M3 paged Decode with tile-local conversion and FP32 softmax."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["table_width"])
def _decode(Q, K, V, Tables, Lengths, Out, SCALE: tl.constexpr,
            HEADS: tl.constexpr, KV_HEADS: tl.constexpr, DIM: tl.constexpr,
            PAGE: tl.constexpr, table_width, TILE: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    kv_head = head // (HEADS // KV_HEADS)
    dims = tl.arange(0, DIM)
    query_offset = (row * HEADS + head) * DIM + dims
    q = tl.load(Q + query_offset).to(tl.float32)
    length = tl.load(Lengths + row)
    maximum = -float("inf")
    denominator = 0.0
    accumulator = tl.full((DIM,), 0, tl.float32)
    for start in range(0, length, TILE):
        tokens = start + tl.arange(0, TILE)
        valid = tokens < length
        if TILE <= PAGE:
            page = tl.load(Tables + row * table_width + start // PAGE)
        else:
            page = tl.load(Tables + row * table_width + tokens // PAGE, valid, 0)
        slots = page * PAGE + tokens % PAGE
        offsets = (slots[:, None] * KV_HEADS + kv_head) * DIM + dims[None, :]
        k = tl.load(K + offsets, valid[:, None], 0.0).to(tl.float32)
        v = tl.load(V + offsets, valid[:, None], 0.0).to(tl.float32)
        score = tl.where(valid, tl.sum(k * q[None, :], 1) * SCALE, -float("inf"))
        updated_max = tl.maximum(maximum, tl.max(score, 0))
        old_weight = tl.exp(maximum - updated_max)
        weights = tl.exp(score - updated_max)
        denominator = denominator * old_weight + tl.sum(weights, 0)
        accumulator = accumulator * old_weight + tl.sum(weights[:, None] * v, 0)
        maximum = updated_max
    tl.store(Out + query_offset, accumulator / tl.maximum(denominator, 1.0))


def paged_decode(q, k, v, tables, lengths, scale):
    q = q.contiguous()
    output = torch.empty_like(q)
    tile = (128 if k.dtype == torch.float8_e4m3fn else 64) if k.size(1) == 16 else 32
    _decode[(q.size(0), q.size(1))](
        q, k, v, tables, lengths, output, scale, q.size(1), k.size(2),
        q.size(2), k.size(1), tables.size(1), tile,
    )
    return output
