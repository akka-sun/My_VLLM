import json
from pathlib import Path
import pytest
from benchmarks.compare import compare
from benchmarks.serve import parse_sse


def test_stream_ignores_role_and_counts_usage():
    events = ['data: {"choices":[{"delta":{"role":"assistant"}}]}', '',
              'data: {"choices":[{"delta":{"content":"hello"}}]}', '',
              'data: {"choices":[],"usage":{"completion_tokens":2}}', '', 'data: [DONE]', '']
    result = parse_sse(events)
    assert result == (['hello'], 2, True)


def test_compare_rejects_different_workloads():
    with pytest.raises(ValueError, match='workload'):
        compare({'workload_sha256':'a','metrics':{}}, {'workload_sha256':'b','metrics':{}})


def test_compare_computes_directions():
    baseline = {'workload_sha256':'a','metrics':{'output_tokens_per_second':10,'ttft_p95_ms':100}}
    candidate = {'workload_sha256':'a','metrics':{'output_tokens_per_second':12,'ttft_p95_ms':80}}
    result = compare(baseline, candidate)
    assert result['output_tokens_per_second'] == pytest.approx(20)
    assert result['ttft_p95_ms'] == pytest.approx(20)


def test_http_stream_end_to_end():
    import asyncio
    import httpx
    from benchmarks.serve import run_one
    async def exercise():
        async def handler(request):
            body = json.loads(request.content)
            assert body['stream_options']['include_usage'] is True
            stream = ('data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
                      'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
                      'data: {"choices":[],"usage":{"completion_tokens":2}}\n\n'
                      'data: [DONE]\n\n')
            return httpx.Response(200, text=stream)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await run_one(client, 'http://example/v1/chat/completions',
                                 {'id':'1','messages':[{'role':'user','content':'hi'}]}, 'm', 10, 2)
    result = asyncio.run(exercise())
    assert result['error'] is None
    assert result['completion_tokens'] == 2
    assert result['ttft_ms'] is not None


def test_compare_function_rejects_configuration_mismatch():
    base = {'workload_sha256': 'same', 'configuration': {'model': 'a'}, 'metrics': {}}
    other = dict(base, configuration={'model': 'b'})
    with pytest.raises(ValueError, match='configuration'):
        compare(base, other)


def test_run_archives_server_metadata_and_excludes_warmup(tmp_path, monkeypatch):
    import sys

    from benchmarks import serve

    workload = tmp_path / 'workload.jsonl'
    workload.write_text('{"id":"fixed","messages":[{"role":"user","content":"question"}]}\n')
    server_metadata = tmp_path / 'server.json'
    server_metadata.write_text('{"model_revision":"fixed-sha","gpu_count":1}')
    calls = []

    async def request(client, url, item, model, max_tokens, timeout):
        calls.append(item['id'])
        return {'id': item['id'], 'ttft_ms': 10, 'e2e_ms': 20,
                'completion_tokens': 3, 'error': None}

    monkeypatch.setattr(serve, 'run_one', request)
    output = tmp_path / 'report'
    monkeypatch.setattr(sys, 'argv', [
        'serve', '--workload', str(workload), '--output', str(output),
        '--url', 'http://localhost:8000', '--model', 'tiny', '--warmup', '2',
        '--server-metadata', str(server_metadata),
    ])
    serve.main()
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['server'] == {'model_revision': 'fixed-sha', 'gpu_count': 1}
    assert manifest['configuration']['warmup'] == 2
    assert calls == ['fixed', 'fixed', 'fixed']
    assert len((output / 'requests.jsonl').read_text().splitlines()) == 1


def test_native_slo_counts_first_token_eos_without_tpot():
    from benchmarks.native_slo import summarize

    one = {'submit': 0.0, 'tokens_ready': [0.05]}
    two = {'submit': 0.0, 'tokens_ready': [0.1, 0.2]}
    assert summarize([one], 1.0)['itl_p99_ms'] is None
    stats = summarize([one, two], 1.0)
    assert stats['requests'] == 2
    assert stats['output_tokens'] == 3
    assert stats['ttft_p95_ms'] == 100.0
    assert stats['itl_samples'] == stats['tpot_samples'] == 1
    assert stats['tpot_ms'] == [100.0]


def test_pd_pipeline_routes_batches_across_decode_replicas():
    from benchmarks.pd_slo import run_pipeline

    prepared, decoded = [], {}

    def prepare(index, batch):
        prepared.append(index)
        return batch * 2

    def decode(worker, index, batch):
        decoded[index] = (worker, batch)

    run_pipeline([1, 2, 3, 4, 5], ['D0', 'D1', 'D2'], prepare, decode)
    assert prepared == [0, 1, 2, 3, 4]
    assert decoded == {0: ('D0', 2), 1: ('D1', 4), 2: ('D2', 6), 3: ('D0', 8), 4: ('D1', 10)}


def test_pinned_slot_capacity_covers_largest_batch_in_whole_pages():
    from benchmarks.pd_slo import slot_bytes

    assert slot_bytes([1, 256, 257, 512, 513], batch_size=2,
                      page_tokens=256, page_bytes=4096) == 4 * 4096


def test_pd_decoder_admission_uses_request_and_page_capacity():
    from benchmarks.pd_slo import select_decoder

    assert select_decoder([{1: 7}, {2: 2}, {}], [4, 4], 3, 10) == 2
    assert select_decoder([{1: 7}, {2: 2}], [4, 4], 3, 10) == 1
    assert select_decoder([{1: 7}, {2: 2}], [4, 4], 2, 10) is None


def test_decode_stage_slo_excludes_prefill_to_decode_gap():
    from benchmarks.pd_slo import decode_stage_slo

    rows = [
        {'submit': 0., 'tokens_ready': [.2, 1.2, 1.24, 1.28]},
        {'submit': 0., 'tokens_ready': [.3]},
        {'submit': 0., 'tokens_ready': [.1, .4]},
    ]
    result = decode_stage_slo(rows)
    assert result['requests_with_d_output'] == 2
    assert result['requests_with_d_intervals'] == 1
    assert result['joint_pass']['200'] == 2
    assert result['ttft_p95_ms'] == 1200.
    assert abs(result['tpot_p95_ms'] - 40.) < 1e-6


def test_prefix_matrix_preserves_workload_and_accounts_for_visual_output_suffix(tmp_path):
    from benchmarks.prefix_fp8_matrix import commands

    jobs = {key: (target, command) for key, target, command, _, _ in commands(tmp_path)}
    assert len(jobs) == 24
    for target, command in jobs.values():
        assert command[command.index('--requests') + 1] == '128'
        assert command[command.index('--output-tokens') + 1] == '512'
        destination = Path(command[command.index('--output') + 1])
        if 'benchmarks.native_vlm_slo' in command:
            assert target == destination.with_name(f'{destination.stem}-on.json')
        else:
            assert target == destination
    for engine in ('text-tp4', 'vision-pd-continuous', 'vision-official'):
        bf16 = jobs[f'{engine}-bf16-prefix'][1]
        fp8 = jobs[f'{engine}-fp8-prefix'][1]
        flag = '--kv-pages' if engine.endswith('official') else '--kv-blocks'
        assert int(fp8[fp8.index(flag) + 1]) == 2 * int(bf16[bf16.index(flag) + 1])
