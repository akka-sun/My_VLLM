"""Compare colocated TP replicas and pipelined P/D with native paged KV."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback

from benchmarks.native_pd import receive
from benchmarks.native_slo import compact_rows, summarize, workload


def restore_sequence(scheduler, prompt, first_token, params):
    from nanovllm.engine.sequence import Sequence, SequenceStatus

    seq = Sequence(prompt, params)
    if scheduler.block_manager.allocate_slots(seq, len(prompt)) is None:
        raise RuntimeError("insufficient destination KV pages")
    seq.num_computed_tokens = len(prompt)
    seq.append_token(first_token)
    seq.status = SequenceStatus.RUNNING
    return seq


def timed_steps(engine, rows):
    """Drain scheduled requests while keeping time and native step composition."""
    trace = []
    schedule = engine.scheduler.schedule

    def record_schedule():
        seqs, varlen = schedule()
        trace[-1].update(prefill_tokens=sum(s.num_scheduled_tokens for s in seqs if s.is_prefill),
                         decode_tokens=sum(s.num_scheduled_tokens for s in seqs if not s.is_prefill),
                         varlen=varlen)
        return seqs, varlen

    engine.scheduler.schedule = record_schedule
    try:
        while not engine.is_finished():
            step = dict(start=perf_counter())
            trace.append(step)
            events, _ = engine.step(stream=True)
            step['end'] = perf_counter()
            for event in events:
                row = rows[event['seq_id']]
                row['tokens_ready'].append(step['end'])
                row['output'].extend(event['token_ids'])
    finally:
        engine.scheduler.schedule = schedule
    return trace


def prefill(engine, ids, prompts, params, path, visual, *, acquire_slot=None):
    scheduler = engine.scheduler
    rows, seqs, trace = {}, {}, []
    started = perf_counter()
    for index in ids:
        request_id = engine.add_request(prompts[index], params)
        offset = engine._visual[request_id][2] if visual else None
        rows[request_id] = dict(index=index, offset=offset, input_tokens=len(prompts[index]))
    admission_end = perf_counter()
    while not scheduler.is_finished():
        start = perf_counter()
        batch, is_prefill = scheduler.schedule()
        if not batch or not is_prefill:
            raise RuntimeError("Prefill stage scheduled no prompt work")
        count = sum(s.num_scheduled_tokens for s in batch)
        first_tokens = engine.run_scheduled(batch, True)
        scheduler.postprocess(batch, first_tokens, True)
        end = perf_counter()
        trace.append(dict(start=start, end=end, prefill_tokens=count, decode_tokens=0))
        for seq in batch:
            if seq.num_completion_tokens == 0:
                continue
            row = rows[seq.seq_id]
            row.update(tokens_ready=[end], output=[seq.last_token], finished_at_prefill=seq.is_finished)
            if not seq.is_finished:
                scheduler.running.remove(seq)
                seqs[seq.seq_id] = seq
            if visual:
                engine._release(seq.seq_id)
    pages = [page for seq in seqs.values() for page in seq.block_table]
    pinned = acquire_slot is not None
    if pinned:
        path = acquire_slot()
    export_start = perf_counter()
    if pages:
        if pinned:
            engine.model_runner.transfer_float_pages(pages, path, True, False, pinned=True)
        else:
            engine.model_runner.call('transfer_float_pages', pages, path, True, False)
    export_end = perf_counter()
    for seq in seqs.values():
        scheduler.block_manager.deallocate(seq)
    handoff = [rows[seq_id] for seq_id in seqs]
    return dict(handoff=handoff, completed=[r for r in rows.values() if r['finished_at_prefill']],
                trace=trace, started=started, admission_end=admission_end,
                export_start=export_start, export_end=export_end, pages=len(pages),
                bytes=len(pages) * engine.model_runner.kv_bytes_per_block * engine.config.tensor_parallel_size)


def decode(engine, items, prompts, params, path, visual, *, acknowledge_import=None):
    started = perf_counter()
    scheduler = engine.scheduler
    rows = {}
    pages = []
    for row in items:
        prompt = prompts[row['index']]
        ids = prompt.inputs.input_ids[0].tolist() if visual else prompt
        seq = restore_sequence(scheduler, ids, row['output'][0], params)
        pages.extend(seq.block_table)
        rows[seq.seq_id] = row
        if visual:
            engine.restore_decode_position(seq.seq_id, row['offset'])
        scheduler.running.append(seq)
    import_start = perf_counter()
    if pages:
        if acknowledge_import is not None:
            engine.model_runner.transfer_float_pages(pages, path, False, False, pinned=True)
        else:
            engine.model_runner.call('transfer_float_pages', pages, path, False, False)
    import_end = perf_counter()
    if acknowledge_import is not None:
        acknowledge_import()
    trace = timed_steps(engine, rows)
    return dict(rows=list(rows.values()), trace=trace, started=started, import_start=import_start,
                import_end=import_end, end=perf_counter())


def colocated(engine, ids, prompts, params):
    rows = {}
    started = perf_counter()
    for index in ids:
        prompt = prompts[index]
        request_id = engine.add_request(prompt, params)
        rows[request_id] = dict(index=index, input_tokens=len(prompt), tokens_ready=[], output=[])
    admission_end = perf_counter()
    trace = timed_steps(engine, rows)
    return dict(rows=list(rows.values()), trace=trace, started=started,
                admission_end=admission_end, end=perf_counter())


def worker(pipe, devices, settings, port):
    os.environ['CUDA_VISIBLE_DEVICES'] = devices
    engine = None
    try:
        from nanovllm import LLM, SamplingParams

        visual = settings['visual']
        if visual:
            from benchmarks.native_vlm_slo import load_prompts
            from nanovllm.engine.paged_vlm_engine import PagedVisualEngine
            items = load_prompts(settings['model'], settings['dataset'], settings['requests'] + 2)
            prompts = [prompt for prompt, _ in items]
            workload_hash = hashlib.sha256(''.join(h for _, h in items[:-2]).encode()).hexdigest()
            engine_class = PagedVisualEngine
        else:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(settings['model'])
            prompts = workload(settings['dataset'], tokenizer, settings['requests'] + 2, 42, chat_template=True)
            workload_hash = hashlib.sha256(json.dumps(prompts[:-2]).encode()).hexdigest()
            engine_class = LLM
        max_len = 3072
        if max(map(len, prompts)) + settings['output_tokens'] > max_len:
            raise ValueError('input plus output limit exceeds the shared 3072-token context')
        engine = engine_class(
            settings['model'], tensor_parallel_size=len(devices.split(',')), distributed_port=port,
            enforce_eager=True, max_model_len=max_len, max_num_batched_tokens=2048,
            enable_chunked_prefill=True, long_prefill_token_threshold=256, max_num_seqs=settings['batch'],
            gpu_memory_utilization=.88 if len(devices.split(',')) == 1 else .8, kv_cache_max_blocks=settings['kv_blocks'],
        )
        engine._vocab_size = len(engine.tokenizer)
        engine.scheduler.block_manager.enable_prefix_caching = False
        params = SamplingParams(temperature=0, max_tokens=settings['output_tokens'])
        warmup = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)
        colocated(engine, range(settings['requests'], settings['requests'] + 2), prompts, warmup)
        pipe.send(('ok', dict(workload_sha256=workload_hash, kv_blocks=engine.config.num_kvcache_blocks,
                              input_lengths=[len(p) for p in prompts[:-2]],
                              kv_page_bytes=engine.model_runner.kv_bytes_per_block)))
        while True:
            command, items, path = pipe.recv()
            if command == 'exit':
                break
            if command == 'open-slots':
                engine.model_runner.open_pinned_kv_slots(items, path)
                pipe.send(('ok', None))
                continue
            if command == 'close-slots':
                engine.model_runner.close_pinned_kv_slots()
                pipe.send(('ok', None))
                continue
            scheduler = engine.scheduler
            before = scheduler.num_preemptions
            partial_before = scheduler.num_partial_prefills
            if visual:
                engine.model_runner.reset_vision_stats()
            if command == 'colocated':
                result = colocated(engine, items, prompts, params)
            elif command == 'prefill':
                result = prefill(engine, items, prompts, params, path, visual)
            elif command == 'prefill-pinned':
                def acquire_slot():
                    pipe.send(('ok', 'needs-slot'))
                    return pipe.recv()

                result = prefill(engine, items, prompts, params, path, visual, acquire_slot=acquire_slot)
            elif command == 'decode':
                result = decode(engine, items, prompts, params, path, visual)
            elif command == 'decode-pinned':
                result = decode(engine, items, prompts, params, path, visual,
                                acknowledge_import=lambda: pipe.send(('ok', 'imported')))
            else:
                raise ValueError(command)
            if scheduler.num_preemptions != before:
                raise RuntimeError('P/D experiment expects enough KV capacity to avoid preemption')
            result['partial_prefills'] = scheduler.num_partial_prefills - partial_before
            if visual:
                result.update(engine.model_runner.vision_stats())
            pipe.send(('ok', result))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        pipe.send(('error', traceback.format_exc()))
    finally:
        if engine is not None:
            engine.exit()
        pipe.close()


@contextmanager
def stages(settings, devices):
    ctx = mp.get_context('spawn')
    peers = []
    try:
        for rank, group in enumerate(devices):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=worker, args=(child, group, settings, settings['port'] + rank))
            process.start()
            child.close()
            peers.append((parent, process))
        ready = [receive(pipe) for pipe, _ in peers]
        assert all(info == ready[0] for info in ready), ready
        yield [pipe for pipe, _ in peers], ready[0]
    finally:
        for pipe, process in peers:
            if process.is_alive():
                try:
                    pipe.send(('exit', None, None))
                except (BrokenPipeError, EOFError):
                    pass
        for pipe, process in peers:
            process.join(20)
            if process.is_alive():
                process.terminate()
                process.join()
            pipe.close()


def run_pipeline(batches, consumers, prepare, consume):
    """Pipeline one producer and one in-flight microbatch per decoder."""
    slots = [None] * len(consumers)
    with ThreadPoolExecutor(max_workers=len(consumers)) as pool:
        for index, batch in enumerate(batches):
            payload = prepare(index, batch)
            slot = index % len(consumers)
            if slots[slot] is not None:
                slots[slot].result()
            slots[slot] = pool.submit(consume, consumers[slot], index, payload)
        for job in slots:
            if job is not None:
                job.result()



def slot_bytes(input_lengths, batch_size, page_tokens, page_bytes):
    return page_bytes * max(
        sum((length + page_tokens - 1) // page_tokens for length in input_lengths[i:i + batch_size])
        for i in range(0, len(input_lengths), batch_size)
    )


def run_mode(pipes, batches, mode, steps_per_rank, *, pinned_slots=0, capacity=0):
    results = {}
    origin = perf_counter()
    if mode == 'colocated':
        def replica(pipe, indices):
            for i in indices:
                submit = perf_counter()
                pipe.send(('colocated', batches[i], None))
                marks = receive(pipe)
                results[i] = dict(submit=submit, colocated=marks)
                print(f'{mode} batch {i + 1}/{len(batches)} done', flush=True)

        with ThreadPoolExecutor(max_workers=len(pipes)) as pool:
            jobs = [pool.submit(replica, pipe, range(rank, len(batches), len(pipes))) for rank, pipe in enumerate(pipes)]
            for job in jobs:
                job.result()
    else:
        p, *decoders = pipes
        with TemporaryDirectory(prefix='nano-pd-slo-', dir='/dev/shm') as directory:
            available = Queue()
            if pinned_slots:
                paths = [str(Path(directory) / f'slot-{i}') for i in range(pinned_slots)]
                for path in paths:
                    with open(path, "wb") as fd:
                        fd.truncate(capacity)
                    available.put(path)
                for pipe in pipes:
                    pipe.send(('open-slots', paths, capacity))
                for pipe in pipes:
                    receive(pipe)
                origin = perf_counter()

            def prepare(i, batch):
                path = str(Path(directory) / str(i))
                results[i] = dict(submit=perf_counter(), slot_wait_seconds=0.0)
                p.send(('prefill-pinned' if pinned_slots else 'prefill', batch, path))
                if pinned_slots:
                    if receive(p) != 'needs-slot':
                        raise RuntimeError('Prefill did not request a host slot')
                    start = perf_counter()
                    path = available.get(timeout=240)
                    results[i]['slot_wait_seconds'] = perf_counter() - start
                    p.send(path)
                return path, receive(p)

            def consume(d, i, payload):
                path, pre = payload
                d.send(('decode-pinned' if pinned_slots else 'decode', pre.pop('handoff'), path))
                if pinned_slots:
                    if receive(d) != 'imported':
                        raise RuntimeError('Decode did not acknowledge the KV import')
                    available.put(path)
                post = receive(d)
                if not pinned_slots:
                    for rank in range(steps_per_rank):
                        Path(f'{path}.{rank}').unlink(missing_ok=True)
                post['rows'].extend(pre.pop('completed'))
                results[i].update(prefill=pre, decode=post, decoder=decoders.index(d))
                print(f'{mode} batch {i + 1}/{len(batches)} done', flush=True)

            run_pipeline(batches, decoders, prepare, consume)
            end = perf_counter()
            if pinned_slots:
                for pipe in pipes:
                    pipe.send(('close-slots', None, None))
                for pipe in pipes:
                    receive(pipe)
    seconds = (perf_counter() if mode == 'colocated' else end) - origin
    rows, traces = [], []
    outputs = {}
    for i, batch in sorted(results.items()):
        source = batch.get('colocated', batch.get('decode'))
        for row in source.pop('rows'):
            index = row.pop('index')
            outputs[index] = row.pop('output')
            times = row['tokens_ready']
            row.update(index=index, submit=batch['submit'], batch=i,
                       first_to_second_ms=1000 * (times[1] - times[0]) if len(times) > 1 else None)
            rows.append(row)
        traces.append(dict(batch=i, **batch))
    data = summarize(rows, seconds)
    data['output_sha256'] = hashlib.sha256(json.dumps([outputs[i] for i in sorted(outputs)]).encode()).hexdigest()
    data.update(clock_origin=origin, batches=traces)
    compact_rows(data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--visual', action='store_true')
    parser.add_argument('--requests', type=int, default=128)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--output-tokens', type=int, default=512)
    parser.add_argument('--groups', nargs='+', default=('0,1', '2,3'))
    parser.add_argument('--pd-only', action='store_true')
    parser.add_argument('--kv-blocks', type=int, default=206)
    parser.add_argument('--transfer-slots', type=int, nargs='+',
                        help='Run a shared-memory baseline and the listed pinned slot counts')
    parser.add_argument('--port', type=int, default=24800)
    args = parser.parse_args()
    groups = [group.split(',') for group in args.groups]
    if min(args.requests, args.batch, args.output_tokens, args.kv_blocks) < 1 or (
        len(groups) < 2 or any(len(g) != len(groups[0]) for g in groups)
        or len({gpu for group in groups for gpu in group}) != sum(map(len, groups))
    ):
        parser.error('require positive workload sizes and equal, disjoint TP groups')
    if args.transfer_slots and (any(len(g) != 1 for g in groups) or min(args.transfer_slots) < 1):
        parser.error('pinned slots require positive counts and single-GPU stages')
    settings = vars(args).copy()
    batches = [list(range(start, min(start + args.batch, args.requests)))
               for start in range(0, args.requests, args.batch)]
    with stages(settings, args.groups) as (pipes, ready):
        data = dict(model=args.model, dataset=str(args.dataset), groups=args.groups, visual=args.visual,
                    requests=args.requests, concurrency=len(groups) * args.batch, output_tokens_limit=args.output_tokens,
                    chunked=True, visual_encoder_tp=False, max_model_len=3072, max_num_batched_tokens=2048,
                    chunk_threshold=256, kv_block_size=256, prefix_caching=False,
                    attention_backend='flash_attn', enforce_eager=True, **ready, modes={})
        if args.transfer_slots:
            modes = [('shm', 0), *((f'pinned-{n}', n) for n in args.transfer_slots)]
            capacity = slot_bytes(ready['input_lengths'], args.batch, data['kv_block_size'], ready['kv_page_bytes'])
            data['pinned_slot_bytes'] = capacity
        else:
            modes = [('pd', 0)] if args.pd_only else [('colocated', 0), ('pd', 0)]
            capacity = 0
        for mode, count in modes:
            run = run_mode(pipes, batches, mode, len(groups[0]), pinned_slots=count, capacity=capacity)
            assert run['requests'] == args.requests
            data['modes'][mode] = run
            args.output.write_text(json.dumps(data, indent=2)+'\n')
            print(mode, run['seconds'], run['output_tokens_per_second'], flush=True)


if __name__ == '__main__':
    main()
