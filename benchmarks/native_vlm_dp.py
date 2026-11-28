"""Small TextVQA DP scaling experiment with two layer-sharded replicas."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback


def worker(conn, devices, model, dataset):
    os.environ['CUDA_VISIBLE_DEVICES'] = devices
    try:
        from types import SimpleNamespace
        from benchmarks.native_slo import measure
        from benchmarks.native_vlm_slo import load_prompts
        from nanovllm.engine.vlm_engine import VisualEngine

        items = load_prompts(model, dataset, 12)
        engine = VisualEngine(model, True, len(devices.split(',')))
        measure(engine, [x[0] for x in items[:2]], SimpleNamespace(max_tokens=3), 2)
        conn.send(('ok', [sample_id for _, sample_id in items]))
        while (selected := conn.recv()) is not None:
            result = measure(engine, [items[i][0] for i in selected], SimpleNamespace(max_tokens=32), 4)
            conn.send(('ok', result))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        conn.send(('error', traceback.format_exc()))
    finally:
        conn.close()


def recv(conn):
    if not conn.poll(180):
        raise TimeoutError('VLM replica did not respond')
    status, value = conn.recv()
    if status != 'ok':
        raise RuntimeError(value)
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--dataset', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--groups', nargs=2, default=['0,1', '2,3'])
    args = p.parse_args()
    ctx = mp.get_context('spawn')
    peers = []
    try:
        for devices in args.groups:
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(child, devices, args.model, args.dataset))
            proc.start()
            child.close()
            peers.append((parent, proc))
        sample = [recv(conn) for conn, _ in peers]
        assert sample[0] == sample[1] and len(sample[0]) == 12
        a, b = [conn for conn, _ in peers]
        result = {}
        for mode in ('dp1', 'dp2'):
            start = time.perf_counter()
            a.send(list(range(12)) if mode == 'dp1' else list(range(0,12,2)))
            if mode == 'dp2':
                b.send(list(range(1,12,2)))
            rows = [recv(a)]
            if mode == 'dp2':
                rows.append(recv(b))
            elapsed = time.perf_counter()-start
            assert sum(r['requests'] for r in rows) == 12
            result[mode] = {'seconds':elapsed, 'output_tokens_per_second':384/elapsed, 'replicas':rows}
            print(mode,384/elapsed,flush=True)
        report = {'model':args.model, 'dataset':str(args.dataset), 'groups':args.groups,
                  'sample_sha256':hashlib.sha256(''.join(sample[0]).encode()).hexdigest(),
                  'results':result}
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    finally:
        for conn, proc in peers:
            if proc.is_alive():
                try:
                    conn.send(None)
                except BrokenPipeError:
                    pass
        for conn, proc in peers:
            proc.join(10)
            if proc.is_alive():
                proc.terminate()
                proc.join()
            conn.close()


if __name__ == '__main__':
    main()
