"""Compare colocated DP replicas with real Nano-vLLM BF16 page handoff."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time
import traceback

from benchmarks.native_slo import workload


def worker(conn, devices, model, port):
    os.environ['CUDA_VISIBLE_DEVICES'] = devices
    from nanovllm import LLM, SamplingParams
    from nanovllm.engine.sequence import Sequence, SequenceStatus
    engine = None
    try:
        engine = LLM(model, tensor_parallel_size=len(devices.split(',')), distributed_port=port,
                     enforce_eager=True, max_model_len=2048, max_num_batched_tokens=4096,
                     max_num_seqs=8, gpu_memory_utilization=.86, kv_cache_max_blocks=128)
        conn.send(('ok', 'ready'))
        scheduler = engine.scheduler
        params = SamplingParams(temperature=0, max_tokens=32, ignore_eos=True)
        while True:
            cmd, items, path, packed = conn.recv()
            if cmd == 'exit':
                break
            if cmd == 'clear-prefix':
                scheduler.block_manager.hash_to_block_id.clear()
                conn.send(('ok', None))
                continue
            start = time.perf_counter()
            if cmd == 'generate':
                out = [r['token_ids'] for r in engine.generate(items, params, use_tqdm=False)]
                conn.send(('ok', {'outputs':out,'generation_ms':(time.perf_counter()-start)*1000}))
                continue
            seqs = [Sequence(item if cmd == 'prefill' else item[0], params) for item in items]
            pages = []
            for seq in seqs:
                added = scheduler.block_manager.allocate_slots(seq, len(seq))
                if added is None:
                    raise RuntimeError('insufficient stage KV pages')
                pages.extend(added)
                seq.status = SequenceStatus.RUNNING
                if cmd == 'prefill':
                    seq.num_scheduled_tokens = len(seq)
            if cmd == 'prefill':
                first = engine.model_runner.call('run', seqs, True)
                middle = time.perf_counter()
                engine.model_runner.call('transfer_float_pages', pages, path, True, packed)
                end = time.perf_counter()
                for seq in seqs:
                    scheduler.block_manager.deallocate(seq)
                conn.send(('ok', {'handoff':list(zip(items, first)), 'pages':len(pages),
                                   'prefill_ms':(middle-start)*1000,'export_ms':(end-middle)*1000}))
            elif cmd == 'decode':
                engine.model_runner.call('transfer_float_pages', pages, path, False, packed)
                middle = time.perf_counter()
                for seq, (_, first) in zip(seqs, items):
                    seq.num_scheduled_tokens = len(seq)
                    scheduler.block_manager.hash_blocks(seq)
                    seq.num_scheduled_tokens = 0
                    seq.num_computed_tokens = len(seq)
                    seq.append_token(first)
                    scheduler.running.append(seq)
                out = {}
                while not engine.is_finished():
                    finished, _ = engine.step()
                    out.update(finished)
                end = time.perf_counter()
                conn.send(('ok', {'outputs':[out[s.seq_id] for s in seqs],
                                   'import_ms':(middle-start)*1000,'decode_ms':(end-middle)*1000}))
            else:
                raise ValueError(cmd)
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        conn.send(('error', traceback.format_exc()))
    finally:
        if engine is not None:
            engine.exit()
        conn.close()


def receive(conn, timeout=240):
    if not conn.poll(timeout):
        raise TimeoutError('Nano-vLLM stage did not respond')
    status, value = conn.recv()
    if status != 'ok':
        raise RuntimeError(value)
    return value


def command(conn, cmd, items, path=None, packed=False):
    conn.send((cmd, items, path, packed))
    return receive(conn)


def run(model, prompts, groups):
    ctx = mp.get_context('spawn')
    peers = []
    try:
        for n, group in enumerate(groups):
            parent, child = ctx.Pipe()
            stage = ctx.Process(target=worker, args=(child, group, model, 8310+n))
            stage.start()
            child.close()
            peers.append((parent, stage))
        for conn, _ in peers:
            receive(conn)
        p, d = [conn for conn, _ in peers]
        batches = [prompts[i:i+2] for i in range(0,len(prompts),2)]
        command(p,'generate',batches[0])
        command(d,'generate',batches[0])
        all_results = {}
        with tempfile.TemporaryDirectory(prefix='nano-pd-', dir='/dev/shm') as temp:
            for mode in ('dp1','dp2','pd-serial','pd-packed','pd-overlap-pageable','pd-overlap'):
                command(p, 'clear-prefix', None)
                command(d, 'clear-prefix', None)
                packed = mode in ('pd-packed','pd-overlap')
                stages, outputs = [], {}
                def handoff(i):
                    path = str(Path(temp)/f'{i}')
                    details = command(p,'prefill',batches[i],path,packed)
                    return path, details
                def decode(i, path, details):
                    result = command(d,'decode',details.pop('handoff'),path,packed)
                    for rank in range(len(groups[0].split(','))):
                        Path(f'{path}.{rank}').unlink()
                    outputs[i] = result.pop('outputs')
                    stages.append(dict(batch=i, **details, **result))
                start = time.perf_counter()
                if mode.startswith('dp'):
                    def replica(conn, indices):
                        for i in indices:
                            result = command(conn,'generate',batches[i])
                            outputs[i] = result.pop('outputs')
                            stages.append(dict(batch=i, **result))
                    if mode == 'dp1':
                        replica(p, range(len(batches)))
                    else:
                        with ThreadPoolExecutor(max_workers=2) as threads:
                            first = threads.submit(replica,p,range(0,len(batches),2))
                            second = threads.submit(replica,d,range(1,len(batches),2))
                            first.result()
                            second.result()
                elif mode.startswith('pd-overlap'):
                    with ThreadPoolExecutor(max_workers=1) as threads:
                        path, details = handoff(0)
                        for i in range(len(batches)):
                            next_job = threads.submit(handoff,i+1) if i+1 < len(batches) else None
                            decode(i,path,details)
                            if next_job:
                                path,details = next_job.result()
                else:
                    for i in range(len(batches)):
                        decode(i,*handoff(i))
                seconds = time.perf_counter()-start
                tokens = sum(len(t) for batch in outputs.values() for t in batch)
                assert tokens == len(prompts)*32
                digest = hashlib.sha256(json.dumps([outputs[i] for i in sorted(outputs)]).encode()).hexdigest()
                all_results[mode] = dict(seconds=seconds, output_tokens=tokens,
                                         tokens_per_second=tokens/seconds, output_sha256=digest,
                                         stages=sorted(stages,key=lambda r:r['batch']))
                print(mode,all_results[mode]['tokens_per_second'],digest,flush=True)
        return all_results
    finally:
        for conn, stage in peers:
            if stage.is_alive():
                try:
                    conn.send(('exit',None,None,False))
                except (BrokenPipeError, EOFError):
                    pass
        for conn, stage in peers:
            stage.join(20)
            if stage.is_alive():
                stage.terminate()
                stage.join()
            conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--groups', nargs=2, default=['0,1','2,3'])
    args = parser.parse_args()
    from transformers import AutoTokenizer
    prompts = workload(args.dataset, AutoTokenizer.from_pretrained(args.model), 8, 42)
    result = run(args.model,prompts,args.groups)
    data = {'model':args.model,'groups':args.groups,'input_lengths':[len(p) for p in prompts],
            'input_sha256':hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
            'output_tokens_per_request':32,'seed':42,'results':result}
    args.output.write_text(json.dumps(data,indent=2)+'\n')


if __name__ == '__main__':
    main()
