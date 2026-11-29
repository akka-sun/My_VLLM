"""Nano-vLLM step-level VLM experiment over a layer-sharded Qwen3-VL adapter."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
from transformers import AutoProcessor

from benchmarks.native_slo import compact_rows, measure
from nanovllm.engine.vlm_engine import Prompt, VisualEngine


def load_prompts(model, dataset, count_requested):
    import pyarrow.parquet as pq

    proc = AutoProcessor.from_pretrained(model, local_files_only=True)
    picks = []
    for batch in pq.ParquetFile(dataset).iter_batches(batch_size=12, columns=['image', 'question']):
        for row in batch.to_pylist():
            raw = row['image']['bytes']
            with Image.open(BytesIO(raw)) as image:
                messages = [{'role': 'user', 'content': [{'type': 'image', 'image': image.convert('RGB')},
                                                        {'type': 'text', 'text': row['question']}]}]
                inputs = proc.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                  return_dict=True, return_tensors='pt')
            count = inputs.input_ids.shape[1]
            if 64 <= count <= 1900:
                picks.append((Prompt(inputs), hashlib.sha256(raw + row['question'].encode()).hexdigest()))
            if len(picks) == count_requested:
                break
        if len(picks) == count_requested:
            break
    assert len(picks) == count_requested
    return picks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', type=int, default=4)
    parser.add_argument('--requests', type=int, default=12)
    parser.add_argument('--concurrency', type=int, default=4)
    parser.add_argument('--output-tokens', type=int, default=512)
    parser.add_argument('--stop-on-eos', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--batch-decode', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--chunked', choices=('both', 'on', 'off'), default='both')
    args = parser.parse_args()
    picks = load_prompts(args.model, args.dataset, args.requests)
    prompts = [p for p,_ in picks]
    # Keep both modes on exactly the same model instance and request-local caches.
    engine = VisualEngine(args.model, False, args.gpus, batch_decode=args.batch_decode)
    chunk_modes = (False, True) if args.chunked == 'both' else (args.chunked == 'on',)
    for chunked in chunk_modes:
        engine.chunked = chunked
        measure(engine, prompts[:2], SimpleNamespace(max_tokens=3), 2)
        engine.scheduler.num_partial_prefills = 0
        data = measure(engine, prompts, SimpleNamespace(max_tokens=args.output_tokens, ignore_eos=not args.stop_on_eos), args.concurrency)
        data.update(chunked=chunked, batch_decode=args.batch_decode, model=args.model, dataset=str(args.dataset),
                    workload_sha256=hashlib.sha256(''.join(x for _,x in picks).encode()).hexdigest(),
                    device_map=engine.device_map, concurrency=args.concurrency)
        target=args.output.with_name(f'{args.output.stem}-{"on" if chunked else "off"}.json')
        if len(prompts) >= 64:
            compact_rows(data)
        target.write_text(json.dumps(data, indent=2)+'\n')
        print({k:v for k,v in data.items() if k not in ('rows','tpot_ms','device_map')}, flush=True)


if __name__ == '__main__':
    main()
