"""Single-process GPU KV copy microbenchmark with explicit host staging."""
import argparse
import json
import statistics
import time

import torch


def benchmark(src, dst, layers, mib, repeats):
    elements = mib * 1024 * 1024 // layers
    source = torch.randint(0, 127, (layers, elements), dtype=torch.uint8, device=src)
    target = torch.empty_like(source, device=dst)
    host = torch.empty(source.shape, dtype=source.dtype, pin_memory=True)
    hs = [torch.empty((min(4, layers), elements), dtype=source.dtype, pin_memory=True) for _ in range(2)]
    with torch.cuda.device(src):
        out = torch.cuda.Stream()
        ready = [torch.cuda.Event() for _ in hs]
    with torch.cuda.device(dst):
        incoming = torch.cuda.Stream()
        done = [torch.cuda.Event() for _ in hs]
    torch.cuda.synchronize(src)

    def pageable():
        d2h = h2d = 0.
        for i in range(layers):
            start = time.perf_counter()
            cpu = source[i].cpu()
            middle = time.perf_counter()
            target[i].copy_(cpu)
            torch.cuda.synchronize(dst)
            end = time.perf_counter()
            d2h += middle - start
            h2d += end - middle
        return [d2h, h2d]

    def packed():
        start = time.perf_counter()
        host.copy_(source, non_blocking=True)
        torch.cuda.synchronize(src)
        middle = time.perf_counter()
        target.copy_(host, non_blocking=True)
        torch.cuda.synchronize(dst)
        return [middle - start, time.perf_counter() - middle]

    def pipeline():
        for j, i in enumerate(range(0, layers, 4)):
            slot = j % len(hs)
            count = min(4, layers - i)
            stage = hs[slot][:count]
            with torch.cuda.stream(out):
                if j >= len(hs):
                    out.wait_event(done[slot])
                stage.copy_(source[i:i + count], non_blocking=True)
                ready[slot].record(out)
            with torch.cuda.stream(incoming):
                incoming.wait_event(ready[slot])
                target[i:i + count].copy_(stage, non_blocking=True)
                done[slot].record(incoming)
        incoming.synchronize()

    rows = {}
    for name, copy in [('pageable_layerwise', pageable), ('pinned_packed', packed), ('pinned_pipeline', pipeline)]:
        for _ in range(3):
            copy()
        times, stages = [], []
        for _ in range(repeats):
            start = time.perf_counter()
            stages.append(copy())
            times.append(time.perf_counter() - start)
        assert torch.equal(source.cpu(), target.cpu()), name
        median = statistics.median(times)
        rows[name] = {'median_ms': median * 1000, 'GiB_s': source.numel() / (2**30 * median),
                      'samples_ms': [x * 1000 for x in times],
                      'd2h_median_ms': statistics.median(x[0] for x in stages) * 1000 if stages[0] else None,
                      'h2d_median_ms': statistics.median(x[1] for x in stages) * 1000 if stages[0] else None}
    return {'src': src, 'dst': dst, 'layers': layers, 'bytes': source.numel(),
            'peer_access': torch.cuda.can_device_access_peer(src, dst), 'results': rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs', nargs='+', default=['0:1', '2:3'])
    p.add_argument('--mib', type=int, nargs='+', default=[28, 112, 448])
    p.add_argument('--layers', type=int, default=28)
    p.add_argument('--repeats', type=int, default=20)
    args = p.parse_args()
    if min(args.layers, args.repeats, *args.mib) < 1:
        p.error('sizes and repeats must be positive')
    print(json.dumps({'torch': torch.__version__, 'runs': [
        benchmark(*map(int, pair.split(':')), args.layers, mib, args.repeats)
        for pair in args.pairs for mib in args.mib]}, indent=2))


if __name__ == '__main__':
    main()
