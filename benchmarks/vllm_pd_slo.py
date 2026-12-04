"""Four-GPU vLLM V1 NIXL test with two TP2 stages."""
import argparse
import hashlib
from io import BytesIO
import json
import multiprocessing as mp
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback

from benchmarks.native_pd import receive
from benchmarks.shared_prefix import add_options, read_system_prompt, system_messages
from benchmarks.pd_slo import run_pipeline
from benchmarks.native_slo import compact_rows, summarize, workload


def load_inputs(settings):
    system_prompt = settings.get("system_prompt", "")
    if settings['visual']:
        from PIL import Image
        import pyarrow.parquet as pq

        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(settings['model'], local_files_only=True)
        prompts, lengths, hashes = [], [], []
        dataset = pq.ParquetFile(settings['dataset'])
        for batch in dataset.iter_batches(batch_size=12, columns=['image', 'question']):
            for row in batch.to_pylist():
                raw = row['image']['bytes']
                with Image.open(BytesIO(raw)) as source:
                    image = source.convert('RGB')
                messages = [{'role': 'user', 'content': [
                    {'type': 'image', 'image': image}, {'type': 'text', 'text': row['question']},
                ]}]
                tokens = processor.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                    return_tensors='pt',
                ).input_ids.shape[1]
                if 64 <= tokens <= 1900:
                    if system_prompt:
                        messages = system_messages(system_prompt, visual=True) + messages
                        tokens = processor.apply_chat_template(
                            messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                            return_tensors="pt").input_ids.shape[1]
                    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    prompts.append(dict(prompt=text, multi_modal_data={'image': image}))
                    lengths.append(tokens)
                    hashes.append(hashlib.sha256(raw + row['question'].encode() + system_prompt.encode()).hexdigest())
                if len(prompts) == settings['requests']:
                    return prompts, lengths, hashlib.sha256(''.join(hashes).encode()).hexdigest()
        raise ValueError('not enough qualifying visual inputs')
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(settings['model'])
    rows = workload(Path(settings['dataset']), tokenizer, settings['requests'], 42, chat_template=True,
                    system_prompt=system_prompt)
    return [dict(prompt_token_ids=ids) for ids in rows], [len(ids) for ids in rows], hashlib.sha256(
        json.dumps(rows).encode()).hexdigest()


def worker(conn, devices, role, settings, side_port):
    os.environ['CUDA_VISIBLE_DEVICES'] = devices
    os.environ['VLLM_NIXL_SIDE_CHANNEL_PORT'] = str(side_port)
    if settings['kv_dtype'] == 'fp8':
        # Ada's FlashAttention backend does not support FP8 KV.
        os.environ.setdefault('VLLM_ATTENTION_BACKEND', 'FLASHINFER')
    try:
        import torch
        torch.set_num_threads(2)
        from vllm import LLMEngine, EngineArgs, SamplingParams
        from vllm.config import KVTransferConfig
        from vllm.sampling_params import RequestOutputKind

        from vllm import __version__
        prompts, lengths, digest = load_inputs(settings)
        # FlashInfer's built-in mixed-batch warmup needs nine sequence slots.
        # The measured driver still submits at most settings['batch'] per stage.
        max_num_seqs = max(settings['batch'], 9) if settings['kv_dtype'] == 'fp8' else settings['batch']
        opts = dict(model=settings['model'], tensor_parallel_size=len(devices.split(',')), dtype='bfloat16', enforce_eager=True,
                    max_model_len=settings["max_model_len"], kv_cache_dtype=settings["kv_dtype"], max_num_batched_tokens=2048, max_num_seqs=max_num_seqs,
                    enable_chunked_prefill=True, enable_prefix_caching=settings["prefix_caching"],
                    disable_custom_all_reduce=True, gpu_memory_utilization=.88 if ',' not in devices else .8,
                    block_size=16, num_gpu_blocks_override=settings['kv_pages'],
                    kv_transfer_config=KVTransferConfig(kv_connector='NixlConnector', kv_role='kv_both'))
        if settings['visual']:
            opts['limit_mm_per_prompt'] = {'image': 1}
            if opts['tensor_parallel_size'] == 1:
                # The test is image-only and bounds expanded prompt length.
                opts.update(limit_mm_per_prompt={'image': 1, 'video': 0}, skip_mm_profiling=True)
        engine = LLMEngine.from_engine_args(EngineArgs(**opts))

        def drain(items, mode, warmup=False):
            start = perf_counter()
            rows = {}
            for item in items:
                i, info = item if mode == 'decode' else (item, None)
                if mode == 'prefill':
                    extra = {'kv_transfer_params': {'do_remote_decode': True, 'do_remote_prefill': False}}
                elif mode == 'decode':
                    extra = {'kv_transfer_params': info['transfer']}
                else:
                    extra = None
                params = SamplingParams(temperature=0, max_tokens=1 if mode == 'prefill' else (
                    4 if warmup else settings['output_tokens']), ignore_eos=mode == 'prefill',
                    extra_args=extra, output_kind=RequestOutputKind.DELTA, detokenize=False)
                # NIXL completion notifications use the producer's request ID.
                request_id = f'warmup-{i}' if warmup else f'request-{i}'
                engine.add_request(request_id, prompts[i], params)
                rows[i] = dict(index=i, input_tokens=lengths[i], ids=[], tokens_ready=[])
            admission_end = perf_counter()
            steps = []
            while engine.has_unfinished_requests():
                step_start = perf_counter()
                events = engine.step()
                now = perf_counter()
                steps.append(dict(start=step_start, end=now, output_tokens=sum(
                    len(req.outputs[0].token_ids) for req in events)))
                for req in events:
                    idx = int(req.request_id.rsplit('-', 1)[1])
                    row = rows[idx]
                    candidate = req.outputs[0]
                    row['ids'].extend(candidate.token_ids)
                    row['tokens_ready'].extend([now] * len(candidate.token_ids))
                    if req.finished:
                        row.update(finish_reason=candidate.finish_reason,
                                   cached_tokens=req.num_cached_tokens,
                                   actual_input_tokens=len(req.prompt_token_ids))
                        if mode == 'prefill':
                            if not req.kv_transfer_params or not req.kv_transfer_params['remote_block_ids']:
                                raise RuntimeError('producer did not publish remote KV')
                            row['transfer'] = req.kv_transfer_params
                        elif mode == 'decode' and (row['cached_tokens'] or 0) < len(req.prompt_token_ids) - 1:
                            raise RuntimeError(f'Decode did not load the remote prompt KV: {row!r}')
            return dict(start=start, admission_end=admission_end, end=perf_counter(),
                        steps=steps, rows=list(rows.values()))

        drain(range(min(2, len(prompts))), 'warmup', True)
        if settings['prefix_caching']:
            engine.reset_prefix_cache()
        conn.send(('ok', {'workload_sha256':digest, 'vllm_version':__version__,
                          'attention_backend':os.environ.get('VLLM_ATTENTION_BACKEND', 'auto')}))
        while True:
            items = conn.recv()
            if items is None:
                break
            conn.send(('ok', drain(items, role)))
    except Exception:
        conn.send(('error', traceback.format_exc()))
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--visual', action='store_true')
    parser.add_argument('--requests', type=int, default=128)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--output-tokens', type=int, default=512)
    parser.add_argument('--groups', nargs='+', default=('0,1', '2,3'))
    parser.add_argument('--kv-pages', type=int, default=3296)
    add_options(parser, official=True)
    args = parser.parse_args()
    settings = vars(args).copy()
    settings["system_prompt"] = read_system_prompt(args)
    if min(args.requests, args.batch, args.output_tokens, args.kv_pages) < 1:
        parser.error('request count, microbatch size and output limit must be positive')
    groups = [group.split(',') for group in args.groups]
    if len(groups) < 2 or any(len(group) != len(groups[0]) for group in groups) or (
            len({gpu for group in groups for gpu in group}) != sum(map(len, groups))):
        parser.error('require equal, disjoint P/D TP groups')
    ctx = mp.get_context('spawn')
    peers = []
    try:
        for index, devices in enumerate(args.groups):
            side = 'prefill' if index == 0 else 'decode'
            port = 24850 + 10 * index
            conn, child = ctx.Pipe()
            process = ctx.Process(target=worker, args=(child, devices, side, settings, port))
            process.start()
            child.close()
            peers.append((conn, process))
        ready = [receive(conn) for conn, _ in peers]
        assert all(info == ready[0] for info in ready)
        p, *decoders = [conn for conn, _ in peers]
        batches = [list(range(start, min(start+args.batch, args.requests)))
                   for start in range(0,args.requests,args.batch)]
        started = perf_counter()
        submitted, phases = {}, {}
        rows, generated = [], {}
        matches = 0

        def prepare(index, batch):
            submitted[index] = perf_counter()
            p.send(batch)
            return receive(p)

        def consume(d, batch, pre):
            items = [(r['index'], r) for r in pre.pop('rows')]
            handoff = perf_counter()
            d.send(items)
            decode = receive(d)
            phases[batch] = dict(batch=batch, submitted=submitted[batch], handoff=handoff,
                                 prefill=pre, decode=decode, items=items, decoder=decoders.index(d))
            print(f'batch {batch+1}/{len(batches)} complete at {perf_counter()-started:.2f}s', flush=True)

        run_pipeline(batches, decoders, prepare, consume)
        phase_records = []
        for batch, record in sorted(phases.items()):
            pre_by_id = dict(record.pop('items'))
            for row in record['decode'].pop('rows'):
                assert row['actual_input_tokens'] == row['input_tokens']
                src = pre_by_id[row['index']]
                tokens = row.pop('ids')
                matches += tokens[:1] == src['ids']
                generated[row['index']] = tokens
                row.update(batch=batch, submit=submitted[batch], prefill_first=src['tokens_ready'][0],
                           remote_pages=len(src['transfer']['remote_block_ids']),
                           prefill_cached_tokens=src['cached_tokens'])
                rows.append(row)
            phase_records.append(record)
        seconds = perf_counter()-started
        assert len(rows) == args.requests and all(1 <= len(r['tokens_ready']) <= args.output_tokens for r in rows)
        result = summarize(rows, seconds)
        result.update(model=args.model, dataset=args.dataset, chunked=True, groups=args.groups, tp=len(groups[0]),
                      concurrency=len(groups)*args.batch, cap=args.output_tokens, connector='NixlConnector',
                      prefix_caching=args.prefix_caching, kv_dtype=args.kv_dtype, nixl_version='0.6.1', kv_page_tokens=16, kv_pages=args.kv_pages, **ready[0],
                      first_token_matches=matches, batches=phase_records,
                      output_sha256=hashlib.sha256(json.dumps([generated[i] for i in sorted(generated)]).encode()).hexdigest())
        compact_rows(result)
        args.output.write_text(json.dumps(result, indent=2)+'\n')
        print({k:v for k,v in result.items() if k not in ('rows','batches','tpot_ms')}, flush=True)
    finally:
        for conn, process in peers:
            if process.is_alive():
                try:
                    conn.send(None)
                except (BrokenPipeError, EOFError):
                    pass
        for conn, process in peers:
            process.join(20)
            if process.is_alive():
                process.terminate()
                process.join()
            conn.close()


if __name__ == '__main__':
    main()
