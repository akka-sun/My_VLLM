"""Profile rank 0 CUDA kernels and uninstrumented wall time for Nano-vLLM steps."""
import argparse
import json
from pathlib import Path
import random
import statistics
import time

import torch
from torch.profiler import ProfilerActivity, profile

from nanovllm import LLM, SamplingParams


def summarize(trace):
    events = json.loads(trace.read_text())['traceEvents']
    totals = {}
    examples = {}
    for event in events:
        if event.get('cat') != 'kernel' or event.get('ph') != 'X':
            continue
        name = event['name']
        lower = name.lower()
        kind = ('nccl' if 'nccl' in lower else 'attention' if 'flash' in lower or 'fmha' in lower else
                'gemm' if any(key in lower for key in ('gemm', 'gemv', 'matmul', 'cutlass', 'cublas')) else 'other')
        totals.setdefault(kind, []).append(event['dur'])
        examples.setdefault(kind, {})[name] = examples.setdefault(kind, {}).get(name, 0) + event['dur']
    assert totals.get('nccl'), 'rank0 trace has no NCCL kernels'
    return {kind: {'sum_ms': sum(durations)/1000, 'calls':len(durations),
                   'top_kernels': sorted(examples[kind].items(),key=lambda x:-x[1])[:3]}
            for kind,durations in totals.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--tp', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    engine = LLM(args.model, tensor_parallel_size=args.tp, enforce_eager=True,
                 max_model_len=2048, max_num_batched_tokens=2048, max_num_seqs=8,
                 gpu_memory_utilization=.85, kv_cache_max_blocks=96)
    results = {}
    rng = random.Random(42)
    metadata = {}
    try:
        for name, batch, length, phase in (
                ('decode-b1',1,128,'decode'), ('decode-b8',8,128,'decode'),
                ('prefill-256',1,256,'prefill'), ('prefill-1501',1,1501,'prefill')):
            rounds = []
            for i in range(8):
                ids = [[rng.randrange(100,20000) for _ in range(length)] for _ in range(batch)]
                sp = SamplingParams(temperature=0, max_tokens=2 if phase=='decode' else 1, ignore_eos=True)
                for prompt in ids:
                    engine.add_request(prompt, sp)
                if phase == 'decode':
                    engine.step()
                torch.cuda.synchronize()
                if i == 7:
                    trace = args.output / f'{name}.trace.json'
                    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                        engine.step()
                        torch.cuda.synchronize()
                    prof.export_chrome_trace(str(trace))
                    kernels = summarize(trace)
                else:
                    start = time.perf_counter()
                    engine.step()
                    torch.cuda.synchronize()
                    elapsed = (time.perf_counter()-start)*1000
                    if i >= 2:
                        rounds.append(elapsed)
                assert engine.is_finished()
            results[name] = {'batch':batch,'input_tokens':length,'phase':phase,
                             'wall_ms':rounds,'median_wall_ms':statistics.median(rounds),'rank0_profile':kernels}
            print(name, 'wall_ms', results[name]['median_wall_ms'],
                  {k:round(v['sum_ms'],3) for k,v in kernels.items()}, flush=True)
        metadata = {'model':args.model,'tp':args.tp,'torch':torch.__version__,'eager':True,
                    'gpu_names':[torch.cuda.get_device_name(i) for i in range(args.tp)],
                    'peer_access':[[None if i==j else torch.cuda.can_device_access_peer(i,j)
                                    for j in range(args.tp)] for i in range(args.tp)]}
    finally:
        engine.exit()
    (args.output/'metrics.json').write_text(json.dumps(dict(metadata=metadata,results=results),indent=2)+'\n')


if __name__ == '__main__':
    main()
