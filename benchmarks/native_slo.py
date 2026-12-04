"""Measure token-ready ITL and TPOT directly from Nano-vLLM engine steps."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

from benchmarks.shared_prefix import add_options, read_system_prompt, system_messages


def workload(path, tokenizer, count, seed, *, chat_template=False, system_prompt=""):
    entries = json.loads(path.read_text(encoding='utf-8'))
    random.Random(seed).shuffle(entries)
    short, long = [], []
    for entry in entries:
        turns = entry.get('conversations', [])
        if not turns or turns[0].get('from') != 'human':
            continue
        text = turns[0]['value']
        tokens = tokenizer.encode(text, add_special_tokens=False)
        # Select the same dataset rows before rendering prompts for the model.
        target = None
        if 32 <= len(tokens) <= 256 and len(short) < count:
            target = short
        elif 720 <= len(tokens) <= 1800 and len(long) < count:
            target = long
        if target is not None:
            if chat_template:
                tokens = tokenizer.apply_chat_template(
                    system_messages(system_prompt) + [{'role': 'user', 'content': text}], tokenize=True,
                    add_generation_prompt=True, enable_thinking=False,
                )
            target.append(tokens)
        if len(short) == len(long) == count:
            break
    return [long.pop(0) if i % 4 == 2 else short.pop(0) for i in range(count)]


def percentile(samples, p):
    return sorted(samples)[math.ceil(p * len(samples)) - 1] if samples else None


def summarize(rows, seconds):
    itl = [1000*(b-a) for r in rows for a,b in zip(r['tokens_ready'], r['tokens_ready'][1:])]
    tpot = [1000*(r['tokens_ready'][-1]-r['tokens_ready'][0])/(len(r['tokens_ready'])-1) for r in rows if len(r['tokens_ready']) > 1]
    return {
        'requests': len(rows), 'output_tokens': sum(len(r['tokens_ready']) for r in rows),
        'tpot_samples': len(tpot), 'seconds': seconds, 'itl_samples': len(itl), 'itl_p99_ms': percentile(itl, .99),
        'ttft_p95_ms': percentile([1000*(r['tokens_ready'][0]-r['submit']) for r in rows], .95),
        'output_tokens_per_second': sum(len(r['tokens_ready']) for r in rows)/seconds,
        'tpot_ms': tpot, 'tpot_slo_over': {str(s): sum(x>s for x in tpot) for s in (10,20,30,50,100,200)},
        'rows': rows,
    }


def compact_rows(data):
    for row in data['rows']:
        times = row.pop('tokens_ready')
        row.update(output_tokens=len(times), ttft_ms=1000*(times[0]-row['submit']),
                   itl_max_ms=1000*max((b-a for a,b in zip(times, times[1:])), default=0))


def measure(engine, prompts, params, concurrency, trace_steps=False):
    rows = {}
    generated = {}
    submitted = 0
    inflight = 0
    completed = 0
    ignore_eos = getattr(params, 'ignore_eos', True)
    eos_ids = getattr(engine.scheduler, 'eos_ids', getattr(engine, 'eos_ids', ()))
    manager = getattr(engine.scheduler, "block_manager", None)
    initial_hits = manager.prefix_hit_tokens if manager else 0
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
            if out['finished']:
                last_token = out['token_ids'][-1]
                rows[out['seq_id']]['stop_reason'] = 'eos' if not ignore_eos and last_token in eos_ids else 'length'
                rows[out['seq_id']]['last_token_id'] = last_token
                inflight -= 1
                completed += 1
                if len(prompts) >= 64 and completed % 32 == 0:
                    print(f'{completed}/{len(prompts)} requests completed after {ready:.1f}s',
                          file=sys.stderr, flush=True)
    if trace_steps:
        engine.scheduler.schedule = schedule
    assert completed == len(prompts)
    counts = [len(row['tokens_ready']) for row in rows.values()]
    assert all(1 <= count <= params.max_tokens for count in counts)
    if ignore_eos:
        assert all(count == params.max_tokens for count in counts)
    data = summarize(list(rows.values()), time.perf_counter()-start)
    data.update(output_cap=params.max_tokens, requests_at_cap=counts.count(params.max_tokens),
                ignore_eos=ignore_eos, eos_token_ids=sorted(eos_ids),
                requests_stopped_by_eos=sum(row['stop_reason'] == 'eos' for row in rows.values()),
                output_sha256=hashlib.sha256(json.dumps(list(generated.values())).encode()).hexdigest(),
                steps=step, pure_decode_steps=steps_with_decode,
                partial_prefill_steps=engine.scheduler.num_partial_prefills,
                preemptions=engine.scheduler.num_preemptions,
                prefix_hit_tokens=manager.prefix_hit_tokens - initial_hits if manager else 0)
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
    p.add_argument('--output-tokens', type=int, default=512)
    p.add_argument('--stop-on-eos', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--chat-template', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--seed', type=int, default=42)
    add_options(p, prefix_default=True)
    p.add_argument("--kv-blocks", type=int)
    args = p.parse_args()
    system_prompt = read_system_prompt(args)
    if system_prompt and not args.chat_template:
        p.error("--system-prompt-file requires chat templates")
    if min(args.requests, args.concurrency) < 2 or args.output_tokens < 2:
        p.error('require at least two requests, concurrent slots and output tokens')
    from nanovllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    prompts = workload(args.dataset, AutoTokenizer.from_pretrained(args.model), args.requests, args.seed,
                       chat_template=args.chat_template, system_prompt=system_prompt)
    context = max(2048, max(map(len, prompts)) + args.output_tokens)
    # With chunking disabled, preempted sequences must fit in one recompute step.
    opts = dict(tensor_parallel_size=args.tp, enforce_eager=True, max_model_len=context,
                max_num_batched_tokens=2048 if args.system_prompt_file and args.chunked else context, max_num_seqs=args.concurrency,
                gpu_memory_utilization=.86, long_prefill_token_threshold=256,
                enable_chunked_prefill=args.chunked, distributed_port=args.port,
                kvcache_block_size=args.kv_page_size, kv_cache_dtype=args.kv_dtype, kv_cache_max_blocks=args.kv_blocks)
    engine = LLM(args.model, **opts)
    engine.scheduler.block_manager.enable_prefix_caching = args.prefix_caching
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
        params = SamplingParams(temperature=0, max_tokens=args.output_tokens, ignore_eos=not args.stop_on_eos)
        engine.generate([[1, 42, 513], [17, 32, 64]], SamplingParams(temperature=0, max_tokens=4, ignore_eos=True), use_tqdm=False)
        data = measure(engine, prompts, params, args.concurrency, args.trace_steps)
        backend = 'triton_decode_flash_attn_prefill' if args.kv_dtype == 'fp8' or args.kv_page_size == 16 else 'flash_attn'
        data.update(attention_backend=backend, kv_block_size=engine.config.kvcache_block_size, prefix_caching=args.prefix_caching, kv_blocks=engine.config.num_kvcache_blocks,
                    kv_page_bytes=engine.model_runner.kv_bytes_per_block,
                    chat_template=args.chat_template, cache_tokenizer_length=args.cache_tokenizer_length, model=args.model, options=opts, seed=args.seed, concurrency=args.concurrency,
                    workload_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest())
        if len(prompts) >= 64 and not args.trace_steps:
            compact_rows(data)
        args.output.write_text(json.dumps(data, indent=2)+'\n')
        print({k:v for k,v in data.items() if k not in ('rows','tpot_ms','step_trace')}, flush=True)
    finally:
        engine.exit()


if __name__ == '__main__':
    main()
