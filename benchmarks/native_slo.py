"""Measure token-ready ITL and TPOT directly from Nano-vLLM engine steps."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time


def workload(path, tokenizer, count, seed):
    entries = json.loads(path.read_text(encoding='utf-8'))
    random.Random(seed).shuffle(entries)
    short, long = [], []
    for entry in entries:
        turns = entry.get('conversations', [])
        if not turns or turns[0].get('from') != 'human':
            continue
        tokens = tokenizer.encode(turns[0]['value'], add_special_tokens=False)
        if 32 <= len(tokens) <= 256 and len(short) < count:
            short.append(tokens)
        elif 720 <= len(tokens) <= 1800 and len(long) < count:
            long.append(tokens)
        if len(short) == len(long) == count:
            break
    return [long.pop(0) if i % 4 == 2 else short.pop(0) for i in range(count)]


def percentile(samples, p):
    return sorted(samples)[math.ceil(p * len(samples)) - 1]


def summarize(rows, seconds):
    itl = [1000*(b-a) for r in rows for a,b in zip(r['tokens_ready'], r['tokens_ready'][1:])]
    tpot = [1000*(r['tokens_ready'][-1]-r['tokens_ready'][0])/(len(r['tokens_ready'])-1) for r in rows]
    return {
        'requests': len(rows), 'seconds': seconds, 'itl_samples': len(itl), 'itl_p99_ms': percentile(itl, .99),
        'ttft_p95_ms': percentile([1000*(r['tokens_ready'][0]-r['submit']) for r in rows], .95),
        'output_tokens_per_second': sum(len(r['tokens_ready']) for r in rows)/seconds,
        'tpot_ms': tpot, 'tpot_slo_over': {str(s): sum(x>s for x in tpot) for s in (10,20,30,50,100,200)},
        'rows': rows,
    }


def measure(engine, prompts, params, concurrency, trace_steps=False):
    rows = {}
    generated = {}
    submitted = 0
    inflight = 0
    start = time.perf_counter()
    step = 0
    steps_with_decode = 0
    step_trace = []
    schedule = None
    if trace_steps:
        schedule = engine.scheduler.schedule

        def traced_schedule():
            batch, is_prefill = schedule()
            step_trace[-1].update(
                prefill_tokens=sum(s.num_scheduled_tokens for s in batch if s.is_prefill),
                decode_tokens=sum(s.num_scheduled_tokens for s in batch if not s.is_prefill),
                sequences=len(batch), varlen=is_prefill,
            )
            return batch, is_prefill

        engine.scheduler.schedule = traced_schedule
    while submitted < len(prompts) or not engine.is_finished():
        # Start with two short prompts. Inject long requests once decode is active.
        limit = min(concurrency, 2) if step < 4 else concurrency
        while inflight < limit and submitted < len(prompts):
            prompt = prompts[submitted]
            submitted += 1
            arrival = time.perf_counter() - start
            seq_id = engine.add_request(prompt, params)
            generated[seq_id] = []
            rows[seq_id] = {'input_tokens': len(prompt), 'submit': arrival, 'tokens_ready': []}
            if trace_steps:
                rows[seq_id]['admission_end'] = time.perf_counter()-start
            inflight += 1
        if trace_steps:
            step_trace.append({'start': time.perf_counter()-start})
        try:
            outputs, net = engine.step(stream=True)
        except Exception:
            if trace_steps:
                engine.scheduler.schedule = schedule
            raise
        ready = time.perf_counter() - start
        if trace_steps:
            step_trace[-1]['end'] = ready
        steps_with_decode += net < 0
        step += 1
        for out in outputs:
            assert len(out['token_ids']) == 1, 'speculative output needs explicit per-token timestamps'
            generated[out['seq_id']].extend(out['token_ids'])
            rows[out['seq_id']]['tokens_ready'].append(ready)
            inflight -= bool(out['finished'])
    if trace_steps:
        engine.scheduler.schedule = schedule
    assert all(len(row['tokens_ready']) == params.max_tokens for row in rows.values())
    data = summarize(list(rows.values()), time.perf_counter()-start)
    data.update(output_sha256=hashlib.sha256(json.dumps(list(generated.values())).encode()).hexdigest(),
                steps=step, pure_decode_steps=steps_with_decode,
                partial_prefill_steps=engine.scheduler.num_partial_prefills,
                preemptions=engine.scheduler.num_preemptions)
    if trace_steps:
        data['step_trace'] = step_trace
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--dataset', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--chunked', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--trace-steps', action='store_true')
    p.add_argument('--cache-tokenizer-length', action='store_true',
                   help='Cache tokenizer length for the request admission A/B')
    p.add_argument('--tp', type=int, default=2)
    p.add_argument('--port', type=int, default=2333)
    p.add_argument('--requests', type=int, default=16)
    p.add_argument('--concurrency', type=int, default=8)
    p.add_argument('--output-tokens', type=int, default=48)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if min(args.requests, args.concurrency) < 2 or args.output_tokens < 2:
        p.error('require at least two requests, concurrent slots and output tokens')
    from nanovllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    opts = dict(tensor_parallel_size=args.tp, enforce_eager=True, max_model_len=2048,
                max_num_batched_tokens=2048, max_num_seqs=args.concurrency,
                gpu_memory_utilization=.86, long_prefill_token_threshold=256,
                enable_chunked_prefill=args.chunked, distributed_port=args.port)
    prompts = workload(args.dataset, AutoTokenizer.from_pretrained(args.model), args.requests, args.seed)
    engine = LLM(args.model, **opts)
    try:
        if args.cache_tokenizer_length:
            class FixedLengthTokenizer:
                def __init__(self, original):
                    self.original = original
                    self.length = len(original)

                def __len__(self):
                    return self.length

                def __getattr__(self, name):
                    return getattr(self.original, name)

            engine.tokenizer = FixedLengthTokenizer(engine.tokenizer)
        params = SamplingParams(temperature=0, max_tokens=args.output_tokens, ignore_eos=True)
        engine.generate([[1, 42, 513], [17, 32, 64]], SamplingParams(temperature=0, max_tokens=4, ignore_eos=True), use_tqdm=False)
        data = measure(engine, prompts, params, args.concurrency, args.trace_steps)
        data.update(cache_tokenizer_length=args.cache_tokenizer_length, model=args.model, options=opts, seed=args.seed, concurrency=args.concurrency,
                    workload_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest())
        args.output.write_text(json.dumps(data, indent=2)+'\n')
        print({k:v for k,v in data.items() if k not in ('rows','tpot_ms','step_trace')}, flush=True)
    finally:
        engine.exit()


if __name__ == '__main__':
    main()
