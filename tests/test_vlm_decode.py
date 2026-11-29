from types import SimpleNamespace

import torch
from transformers import DynamicCache

from nanovllm.engine.vlm_engine import pack_decode_cache


def test_decode_cache_masks_padding_and_restores_each_request():
    sequences = []
    for length in (2, 4):
        kv = torch.arange(length, dtype=torch.float32).reshape(1, 1, length, 1)
        cache = DynamicCache()
        cache.update(kv, kv + 10, 0)
        sequences.append(SimpleNamespace(cache=cache))
    cache, mask = pack_decode_cache(sequences, [2, 4], torch.device("cpu"))
    assert cache.get_mask_sizes(torch.tensor([4]), 0) == (5, 0)
    assert mask.tolist() == [[False, False, True, True, True], [True] * 5]
    last = torch.tensor([[[[20.0]]], [[[40.0]]]])
    cache.update(last, last + 10, 0)
    for sequence, expected in zip(sequences, ([0, 1, 20], [0, 1, 2, 3, 40])):
        assert sequence.cache.layers[0].keys.flatten().tolist() == expected
        assert sequence.cache.layers[0].values.flatten().tolist() == [n + 10 for n in expected]


def test_batched_sdpa_matches_serial_for_unequal_contexts():
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

    torch.manual_seed(42)
    config = Qwen3VLTextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3]},
        attn_implementation="sdpa",
    )
    model = Qwen3VLTextModel(config).eval()
    lengths = [3, 7]
    tokens = torch.tensor([[11], [15]])
    positions = torch.tensor([2, 5]).view(1, 2, 1).expand(3, -1, -1)
    with torch.inference_mode():
        prompts = [torch.arange(length)[None] for length in lengths]
        serial = [model(input_ids=prompt, use_cache=True).past_key_values for prompt in prompts]
        batched = [SimpleNamespace(cache=model(input_ids=prompt, use_cache=True).past_key_values)
                   for prompt in prompts]
        expected = torch.cat([
            model(input_ids=tokens[row:row + 1], position_ids=positions[:, row:row + 1],
                  past_key_values=cache, use_cache=True).last_hidden_state
            for row, cache in enumerate(serial)
        ])
        cache, mask = pack_decode_cache(batched, lengths, tokens.device)
        actual = model(input_ids=tokens, position_ids=positions, attention_mask=mask,
                       past_key_values=cache, use_cache=True).last_hidden_state
        torch.testing.assert_close(actual, expected)
        for request, expected_cache in zip(batched, serial):
            for actual_layer, expected_layer in zip(request.cache.layers, expected_cache.layers):
                torch.testing.assert_close(actual_layer.keys, expected_layer.keys)
                torch.testing.assert_close(actual_layer.values, expected_layer.values)
