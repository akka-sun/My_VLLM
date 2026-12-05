"""Compare colocated TP replicas and pipelined P/D with native paged KV."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from multiprocessing.connection import wait
from queue import Queue
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback

from benchmarks.native_pd import receive
from benchmarks.shared_prefix import add_options, read_system_prompt
from benchmarks.native_slo import compact_rows, percentile, summarize, workload


def restore_sequence(scheduler, prompt, first_token, params, *, reuse=False, image_key=None):
    from nanovllm.engine.sequence import Sequence, SequenceStatus

    seq = Sequence(prompt, params)
    seq.block_size = scheduler.block_size
    if not reuse:
        seq.prefix_cache_limit = 0
    if image_key is not None:
        seq.prefix_image_key = image_key
    manager = scheduler.block_manager
    hits = manager.get_computed_blocks(seq)
    seq.imported_prefix_blocks = len(hits)
    if manager.allocate_slots(seq, len(prompt) - len(hits) * seq.block_size, hits) is None:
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
    initial_hits = scheduler.block_manager.prefix_hit_tokens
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
            image_key = getattr(seq, 'prefix_image_key', None)
            if image_key is not None and not seq.is_finished:
                row['prefix_image_key'] = (image_key[0], image_key[1].hex())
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
            engine.model_runner.call('transfer_pinned_pages', pages, path, True)
        else:
            engine.model_runner.call('transfer_float_pages', pages, path, True, False)
    export_end = perf_counter()
    for seq in seqs.values():
        scheduler.block_manager.deallocate(seq)
    handoff = [rows[seq_id] for seq_id in seqs]
    return dict(handoff=handoff, completed=[r for r in rows.values() if r['finished_at_prefill']],
                trace=trace, started=started, admission_end=admission_end,
                export_start=export_start, export_end=export_end, pages=len(pages),
                prefix_hit_tokens=scheduler.block_manager.prefix_hit_tokens - initial_hits,
                bytes=len(pages) * engine.model_runner.kv_bytes_per_block * engine.config.tensor_parallel_size)


def import_decode(engine, items, prompts, params, path, visual, *, pinned):
    started = perf_counter()
    scheduler = engine.scheduler
    rows = {}
    pages, spans, restored = [], [], []
    manager = scheduler.block_manager
    source_count = reused = 0
    for row in items:
        prompt = prompts[row['index']]
        ids = prompt.inputs.input_ids[0].tolist() if visual else prompt
        key = row.pop('prefix_image_key', None)
        image_key = (key[0], bytes.fromhex(key[1])) if key else None
        reuse = manager.enable_prefix_caching and (not visual or image_key is not None)
        seq = restore_sequence(scheduler, ids, row['output'][0], params, reuse=reuse, image_key=image_key)
        skip = seq.imported_prefix_blocks
        if len(seq.block_table) > skip:
            span = (source_count + skip, source_count + len(seq.block_table))
            if spans and spans[-1][1] == span[0]:
                spans[-1] = (spans[-1][0], span[1])
            else:
                spans.append(span)
            pages.extend(seq.block_table[skip:])
        source_count += len(seq.block_table)
        reused += skip
        restored.append(seq)
        rows[seq.seq_id] = row
        if visual:
            engine.restore_decode_position(seq.seq_id, row['offset'])
        scheduler.running.append(seq)
    import_start = perf_counter()
    transfer_plan = (source_count, spans) if reused else None
    if pages:
        if pinned:
            engine.model_runner.call('transfer_pinned_pages', pages, path, False, transfer_plan)
        else:
            engine.model_runner.call('transfer_float_pages', pages, path, False, False, transfer_plan)
    import_end = perf_counter()
    for seq in restored:
        start = seq.imported_prefix_blocks * seq.block_size
        seq.num_scheduled_tokens = seq.num_prompt_tokens - start
        seq.num_computed_tokens = start
        manager.hash_blocks(seq)
        seq.num_computed_tokens = seq.num_prompt_tokens
        seq.num_scheduled_tokens = 0
    return rows, dict(started=started, import_start=import_start, import_end=import_end,
                      decode_prefix_hit_tokens=reused * scheduler.block_size,
                      imported_pages=len(pages))


def decode(engine, items, prompts, params, path, visual, *, acknowledge_import=None):
    rows, marks = import_decode(engine, items, prompts, params, path, visual,
                                pinned=acknowledge_import is not None)
    if acknowledge_import is not None:
        acknowledge_import()
    trace = timed_steps(engine, rows)
    return dict(rows=list(rows.values()), trace=trace, **marks, end=perf_counter())


def continuous_decoder(pipe, engine, prompts, params, visual):
    active, trace = {}, []
    scheduler = engine.scheduler
    before = scheduler.num_preemptions
    while True:
        if not active or pipe.poll():
            command, payload, path = pipe.recv()
            if command == 'stop':
                if active:
                    raise RuntimeError('Decode received stop with outstanding requests')
                pipe.send(('ok', trace))
                return
            if command not in ('import', 'import-pinned'):
                raise ValueError(command)
            batch, items = payload
            rows, marks = import_decode(engine, items, prompts, params, path, visual,
                                        pinned=command == 'import-pinned')
            active.update(rows)
            pipe.send(('ok', ('imported', batch, marks)))
        if active:
            start = perf_counter()
            events, count = engine.step(stream=True)
            end = perf_counter()
            trace.append(dict(start=start, end=end, decode_tokens=-count, active=len(active)))
            if scheduler.num_preemptions != before:
                raise RuntimeError('reserved Decode capacity was insufficient')
            completed = []
            for event in events:
                request_id = event['seq_id']
                row = active[request_id]
                row['tokens_ready'].append(end)
                row['output'].extend(event['token_ids'])
                if event['finished']:
                    completed.append(active.pop(request_id))
            if completed:
                pipe.send(('ok', ('completed', completed, end)))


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
            import torch

            # The four workers prepare identical CPU inputs concurrently.
            # Cap preprocessing threads without changing timed engine work.
            original_threads = torch.get_num_threads()
            torch.set_num_threads(min(original_threads, 2))
            try:
                items = load_prompts(settings['model'], settings['dataset'],
                                     settings['requests'] + 2, settings['system_prompt'])
            finally:
                torch.set_num_threads(original_threads)
            prompts = [prompt for prompt, _ in items]
            workload_hash = hashlib.sha256(''.join(h for _, h in items[:-2]).encode()).hexdigest()
            engine_class = PagedVisualEngine
        else:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(settings['model'])
            prompts = workload(settings['dataset'], tokenizer, settings['requests'] + 2, 42, chat_template=True,
                               system_prompt=settings['system_prompt'])
            workload_hash = hashlib.sha256(json.dumps(prompts[:-2]).encode()).hexdigest()
            engine_class = LLM
        max_len = 4096 if settings["system_prompt"] else 3072
        if max(map(len, prompts)) + settings['output_tokens'] > max_len:
            raise ValueError('input plus output limit exceeds the configured context')
        engine = engine_class(
            settings['model'], tensor_parallel_size=len(devices.split(',')), distributed_port=port,
            enforce_eager=True, max_model_len=max_len, max_num_batched_tokens=2048,
            enable_chunked_prefill=True, long_prefill_token_threshold=256, max_num_seqs=settings.get('decode_capacity') or settings['batch'],
            gpu_memory_utilization=.88 if len(devices.split(',')) == 1 else .8, kv_cache_max_blocks=settings['kv_blocks'],
            kvcache_block_size=settings['kv_page_size'], kv_cache_dtype=settings['kv_dtype'],
        )
        engine._vocab_size = len(engine.tokenizer)
        engine.scheduler.block_manager.enable_prefix_caching = False
        params = SamplingParams(temperature=0, max_tokens=settings['output_tokens'])
        warmup = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)
        colocated(engine, range(settings['requests'], settings['requests'] + 2), prompts, warmup)
        engine.scheduler.block_manager.enable_prefix_caching = settings["prefix_caching"]
        pipe.send(('ok', dict(workload_sha256=workload_hash, kv_blocks=engine.config.num_kvcache_blocks,
                              input_lengths=[len(p) for p in prompts[:-2]],
                              kv_page_bytes=engine.model_runner.kv_bytes_per_block)))
        while True:
            command, items, path = pipe.recv()
            if command == 'exit':
                break
            if command == 'open-slots':
                engine.model_runner.call('open_pinned_kv_slots', items, path)
                pipe.send(('ok', None))
                continue
            if command == 'close-slots':
                engine.model_runner.call('close_pinned_kv_slots')
                pipe.send(('ok', None))
                continue
            if command == 'continuous':
                continuous_decoder(pipe, engine, prompts, params, visual)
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
            stage_settings = settings
            if rank and settings.get('pd_only') and settings.get('prefill_prefix_only'):
                stage_settings = settings | {'prefix_caching': False}
            process = ctx.Process(target=worker, args=(child, group, stage_settings, settings['port'] + rank))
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


def select_decoder(active, pages, request_limit, page_limit):
    candidates = [i for i, requests in enumerate(active)
                  if len(requests) + len(pages) <= request_limit
                  and sum(requests.values()) + sum(pages) <= page_limit]
    return min(candidates, key=lambda i: (len(active[i]), i), default=None)


def run_continuous(pipes, batches, prepare, available, input_lengths, settings, page_limit, results,
                   *, pinned_slots, steps_per_rank):
    _, *decoders = pipes
    reservations = [{} for _ in decoders]
    importing, by_index = {}, {}
    for decoder in decoders:
        decoder.send(('continuous', None, None))
    pending = None
    inflight = cursor = finished = 0
    total = sum(map(len, batches))
    with ThreadPoolExecutor(max_workers=1) as pool:
        while finished < total or importing:
            if pending is None and cursor < len(batches):
                batch = batches[cursor]
                if inflight + len(batch) <= settings['inflight']:
                    inflight += len(batch)
                    pending = (cursor, pool.submit(prepare, cursor, batch))
                    cursor += 1
            if pending is not None and pending[1].done():
                index, job = pending
                path, pre = job.result()
                items = pre['handoff']
                pages = [(input_lengths[row['index']] + settings['output_tokens'] - 2) // settings['kv_page_size'] + 1
                         for row in items]
                target = select_decoder(reservations, pages, settings['decode_capacity'], page_limit)
                if target is None and any(len(active) + len(pages) <= settings['decode_capacity']
                                          for active in reservations):
                    results[index]['kv_reservation_delayed'] = True
                if target is not None:
                    pending = None
                    results[index].update(
                        prefill=pre, decode={'rows': pre.pop('completed')}, decoder=target,
                        reserved_decode_pages=sum(reservations[target].values()) + sum(pages),
                        active_decode_requests=len(reservations[target]) + len(pages),
                    )
                    early_count = len(results[index]['decode']['rows'])
                    inflight -= early_count
                    finished += early_count
                    pre.pop('handoff')
                    if items:
                        for row, budget in zip(items, pages):
                            key = row['index']
                            reservations[target][key] = budget
                            by_index[key] = index
                        importing[index] = path
                        decoders[target].send(('import-pinned' if pinned_slots else 'import', (index, items), path))
                    elif pinned_slots:
                        available.put(path)
            for decoder in wait(decoders, timeout=.005):
                target = decoders.index(decoder)
                event, payload, marks = receive(decoder)
                if event == 'imported':
                    results[payload]['decode'].update(marks)
                    path = importing.pop(payload)
                    if pinned_slots:
                        available.put(path)
                    else:
                        for rank in range(steps_per_rank):
                            Path(f'{path}.{rank}').unlink(missing_ok=True)
                elif event == 'completed':
                    for row in payload:
                        key = row['index']
                        batch = results[by_index.pop(key)]['decode']
                        batch['rows'].append(row)
                        batch['end'] = marks
                        reservations[target].pop(key)
                    inflight -= len(payload)
                    finished += len(payload)
                    if finished % 16 < len(payload) or finished == total:
                        print(f'continuous {finished}/{total} requests complete', flush=True)
                else:
                    raise ValueError(event)
    for decoder in decoders:
        decoder.send(('stop', None, None))
    return [receive(decoder) for decoder in decoders]


def decode_stage_slo(rows):
    """Measure the D output stream independently of the P-to-D handoff."""
    ttft, itl, tpot = [], [], []
    joint = {str(limit): 0 for limit in (100, 200, 500)}
    for row in rows:
        times = row['tokens_ready'][1:]
        if not times:
            continue
        gaps = [1000 * (b - a) for a, b in zip(times, times[1:])]
        first = 1000 * (times[0] - row['submit'])
        average = 1000 * (times[-1] - times[0]) / len(gaps) if gaps else None
        longest = max(gaps, default=0)
        row.update(d_ttft_ms=first, d_itl_max_ms=longest, d_tpot_ms=average)
        ttft.append(first)
        itl.extend(gaps)
        if average is not None:
            tpot.append(average)
        for limit in joint:
            joint[limit] += longest <= int(limit) and (average is None or average <= 100)
    return dict(requests_with_d_output=len(ttft), requests_with_d_intervals=len(tpot),
                ttft_p95_ms=percentile(ttft, .95), itl_p99_ms=percentile(itl, .99),
                tpot_p95_ms=percentile(tpot, .95), joint_pass=joint)


def run_mode(pipes, batches, mode, steps_per_rank, *, pinned_slots=0, capacity=0,
             continuous=None, ready=None):
    results = {}
    decoder_traces = None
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
                    for filename in ([f'{path}.{rank}' for rank in range(steps_per_rank)]
                                     if steps_per_rank > 1 else [path]):
                        with open(filename, "wb") as fd:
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

            if continuous:
                decoder_traces = run_continuous(pipes, batches, prepare, available,
                                                ready['input_lengths'], continuous,
                                                ready['kv_blocks'], results, pinned_slots=pinned_slots,
                                                steps_per_rank=steps_per_rank)
            else:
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
    data['decode_prefix_hit_tokens'] = sum(batch.get('decode', {}).get('decode_prefix_hit_tokens', 0) for batch in traces)
    data['imported_pages'] = sum(batch.get('decode', {}).get('imported_pages', 0) for batch in traces)
    data['prefix_hit_tokens'] = sum(batch.get('prefill', {}).get('prefix_hit_tokens', 0) for batch in traces)
    data.update(clock_origin=origin, batches=traces, decoder_traces=decoder_traces)
    if mode != 'colocated':
        data['decode_stage_slo'] = decode_stage_slo(rows)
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
    parser.add_argument('--prefill-prefix-only', action='store_true')
    parser.add_argument('--kv-blocks', type=int)
    parser.add_argument('--transfer-slots', type=int, nargs='+',
                        help='Run a shared-memory baseline and the listed pinned slot counts')
    parser.add_argument('--pinned-only', action='store_true')
    parser.add_argument('--continuous', action='store_true')
    parser.add_argument('--decode-capacity', type=int, default=16)
    parser.add_argument('--inflight', type=int, default=32)
    parser.add_argument('--port', type=int, default=24800)
    add_options(parser)
    args = parser.parse_args()
    if args.kv_blocks is None:
        args.kv_blocks = 206 * 256 // max(1, args.kv_page_size)
    groups = [group.split(',') for group in args.groups]
    if min(args.requests, args.batch, args.output_tokens, args.kv_blocks) < 1 or (
        len(groups) < 2 or any(len(g) != len(groups[0]) for g in groups)
        or len({gpu for group in groups for gpu in group}) != sum(map(len, groups))
    ):
        parser.error('require positive workload sizes and equal, disjoint TP groups')
    if args.transfer_slots and min(args.transfer_slots) < 1:
        parser.error('pinned slot counts must be positive')
    if args.continuous and (args.decode_capacity < args.batch or args.inflight < args.batch
                            or (not args.transfer_slots and not args.pd_only)):
        parser.error('continuous mode requires P/D and capacity for at least one microbatch')
    if args.prefill_prefix_only and not (args.pd_only and args.prefix_caching):
        parser.error('--prefill-prefix-only requires --pd-only and --prefix-caching')
    settings = vars(args).copy()
    settings["system_prompt"] = read_system_prompt(args)
    if not args.continuous:
        settings['decode_capacity'] = None
    batches = [list(range(start, min(start + args.batch, args.requests)))
               for start in range(0, args.requests, args.batch)]
    with stages(settings, args.groups) as (pipes, ready):
        if args.continuous and any(
            sum((ready['input_lengths'][i] + args.output_tokens - 2) // args.kv_page_size + 1 for i in batch)
            > ready['kv_blocks'] for batch in batches
        ):
            raise ValueError('at least one microbatch exceeds Decode KV capacity')
        data = dict(model=args.model, dataset=str(args.dataset), groups=args.groups, visual=args.visual,
                    requests=args.requests, concurrency=args.inflight if args.continuous else len(groups) * args.batch, output_tokens_limit=args.output_tokens,
                    chunked=True, visual_encoder_tp=False, max_model_len=4096 if settings["system_prompt"] else 3072, max_num_batched_tokens=2048,
                    chunk_threshold=256, kv_block_size=args.kv_page_size, prefix_caching=args.prefix_caching,
                    prefill_prefix_only=args.prefill_prefix_only, kv_dtype=args.kv_dtype,
                    attention_backend='triton_decode_flash_attn_prefill' if args.kv_dtype == 'fp8' or args.kv_page_size == 16 else 'flash_attn', enforce_eager=True, **ready, modes={})
        if args.continuous:
            data.update(microbatch_size=args.batch, decode_capacity=args.decode_capacity,
                        decode_policy='continuous')
        if args.transfer_slots:
            modes = [] if args.pinned_only else [('continuous-shm' if args.continuous else 'shm', 0)]
            modes.extend((f'{"continuous-" if args.continuous else ""}pinned-{n}', n)
                         for n in args.transfer_slots)
            capacity = slot_bytes(ready['input_lengths'], args.batch, data['kv_block_size'], ready['kv_page_bytes'])
            data['pinned_slot_bytes'] = capacity * len(groups[0])
        else:
            if args.continuous:
                modes = [('continuous-shm', 0)]
            else:
                modes = [('pd', 0)] if args.pd_only else [('colocated', 0), ('pd', 0)]
            capacity = 0
        for mode, count in modes:
            run = run_mode(pipes, batches, mode, len(groups[0]), pinned_slots=count, capacity=capacity,
                           continuous=settings if args.continuous else None, ready=ready)
            assert run['requests'] == args.requests
            data['modes'][mode] = run
            args.output.write_text(json.dumps(data, indent=2)+'\n')
            print(mode, run['seconds'], run['output_tokens_per_second'], flush=True)


if __name__ == '__main__':
    main()
