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


def test_paged_visual_positions_cover_chunk_and_decode():
    from nanovllm.models.qwen3_vl import scheduled_visual_slice

    positions = [[0, 1, 2, 2, 3], [0, 1, 2, 3, 4], [0, 1, 2, 3, 4]]
    axes, first, last, destinations = scheduled_visual_slice(
        positions, [2, 3], 0, start=3, end=7, batch_start=10,
    )
    assert axes == [[2, 3, 5, 6], [3, 4, 5, 6], [3, 4, 5, 6]]
    assert (first, last, destinations) == (1, 2, [10])


def test_visual_requests_do_not_share_pages_by_placeholder_tokens():
    from nanovllm.engine.block_manager import BlockManager
    from nanovllm.engine.sequence import Sequence

    manager = BlockManager(4, Sequence.block_size, enable_prefix_caching=False)
    prompt = [151655] * (Sequence.block_size + 1)
    first = Sequence(prompt)
    first.num_scheduled_tokens = Sequence.block_size
    assert manager.allocate_slots(first, first.num_scheduled_tokens) is not None
    manager.hash_blocks(first)
    second = Sequence(prompt)
    assert manager.get_computed_blocks(second) == []
    assert manager.hash_to_block_id == {}


def test_visual_input_hash_uses_pixels_and_grid():
    from nanovllm.models.qwen3_vl import visual_input_key

    pixels = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    grid = [[1, 2, 2]]
    assert visual_input_key(pixels, grid) == visual_input_key(pixels.clone(), grid)
    assert visual_input_key(pixels, grid) != visual_input_key(pixels + 1, grid)
    assert visual_input_key(pixels, grid) != visual_input_key(pixels, [[1, 1, 4]])


def test_packed_vision_qkv_shards_each_projection():
    from nanovllm.models.qwen3_vl_paged import VisionQKV

    linear = object.__new__(VisionQKV)
    linear.tp_size = 2
    linear.tp_rank = 1
    linear.tp_dim = 0
    linear.num_heads = linear.num_kv_heads = 1
    linear.head_size = 2
    param = torch.nn.Parameter(torch.empty(6))
    linear.weight_loader(param, torch.arange(12, dtype=torch.float32))
    assert param.tolist() == [2, 3, 6, 7, 10, 11]


def test_pd_restore_reserves_decode_at_transferred_prompt_boundary():
    from benchmarks.pd_slo import restore_sequence
    from nanovllm.engine.scheduler import Scheduler
    from nanovllm.engine.sequence import Sequence
    from nanovllm.sampling_params import SamplingParams

    cfg = SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=256, eos=9,
                          kvcache_block_size=Sequence.block_size, num_kvcache_blocks=8)
    scheduler = Scheduler(cfg)
    length = Sequence.block_size
    seq = restore_sequence(scheduler, [1] * length, 7, SamplingParams(max_tokens=4))
    assert seq.num_computed_tokens == length
    assert seq.completion_token_ids == [7]
    assert len(seq.block_table) == 1
    scheduler.running.append(seq)
    scheduled, is_prefill = scheduler.schedule()
    assert scheduled == [seq] and not is_prefill
    assert len(seq.block_table) == 2


def test_pd_import_reuses_completed_local_prefix_without_uploading_it():
    from benchmarks.pd_slo import import_decode
    from nanovllm.engine.scheduler import Scheduler
    from nanovllm.sampling_params import SamplingParams

    config = SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=256, eos=9,
                             kvcache_block_size=16, num_kvcache_blocks=8)
    scheduler = Scheduler(config)
    transfers = []
    engine = SimpleNamespace(scheduler=scheduler,
                             model_runner=SimpleNamespace(call=lambda *args: transfers.append(args)))
    prompts = [[1] * 16 + [2], [1] * 16 + [3]]
    params = SamplingParams(max_tokens=4)
    import_decode(engine, [{'index': 0, 'output': [7]}], prompts, params, 'slot', False, pinned=True)
    first = scheduler.running.popleft()
    prefix_page = first.block_table[0]
    scheduler.block_manager.deallocate(first)
    _, marks = import_decode(
        engine, [{'index': 1, 'output': [7]}], prompts, params, 'slot', False, pinned=True)
    second = scheduler.running[0]
    assert second.block_table[0] == prefix_page
    assert transfers[-1] == ('transfer_pinned_pages', second.block_table[1:], 'slot', False, (2, [(1, 2)]))
    assert marks['decode_prefix_hit_tokens'] == 16 and marks['imported_pages'] == 1
