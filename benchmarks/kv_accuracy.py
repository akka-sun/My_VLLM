"""Paired MMLU and TextVQA accuracy checks for Nano-vLLM KV dtypes."""
import argparse
import json
import random
import re
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq


LETTERS = "ABCD"
NUMBER_WORDS = "zero one two three four five six seven eight nine ten".split()


def normalize(text):
    text = text.lower().strip()
    text = re.sub(r'(?<=\d),(?=\d)', '', text)
    text = re.sub(r'(?<!\d)\.|\.(?!\d)', '', text)
    text = re.sub(r'[^\w\s.\x27]', ' ', text)
    return ' '.join(str(NUMBER_WORDS.index(w)) if w in NUMBER_WORDS else w
                    for w in text.split() if w not in {'a', 'an', 'the'})


def mmlu_prediction(text):
    text = text.replace('*', '').replace('`', '').strip()
    match = re.match(r'^(?:Answer:\s*)?\(?([A-D])(?=\b|$)', text, re.I)
    return match[1].upper() if match else None


def textvqa_score(prediction, answers):
    matches = [normalize(prediction) == normalize(answer) for answer in answers]
    return sum(min(1, (sum(matches) - match) / 3) for match in matches) / len(matches)


def load_samples(args):
    from transformers import AutoProcessor, AutoTokenizer
    from PIL import Image
    from nanovllm.engine.vlm_engine import Prompt

    file = pq.ParquetFile(args.dataset)
    indices = set(random.Random(args.seed).sample(range(file.metadata.num_rows), args.requests))
    if args.task == 'mmlu':
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        table = file.read(columns=['question', 'choices', 'answer'])
        samples = []
        for index in sorted(indices):
            row = table.slice(index, 1).to_pylist()[0]
            choices = '\n'.join(f'{letter}. {choice}' for letter, choice in zip(LETTERS, row['choices']))
            messages = [
                {'role': 'system', 'content': 'Solve the multiple-choice question and reply with exactly one option letter.'},
                {'role': 'user', 'content': row['question'] + '\n' + choices},
            ]
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                enable_thinking=False)
            # Force the common answer prefix into the prompt so the selected
            # option is measured after attending to the cached question.
            samples.append((index, ids + tokenizer.encode('Answer:', add_special_tokens=False),
                            LETTERS[row['answer']]))
        return samples

    processor = AutoProcessor.from_pretrained(args.model)
    samples = []
    offset = 0
    for batch in file.iter_batches(batch_size=32, columns=['image', 'question', 'answers', 'question_id']):
        for i in range(batch.num_rows):
            if i + offset not in indices:
                continue
            row = batch.slice(i, 1).to_pylist()[0]
            with Image.open(BytesIO(row['image']['bytes'])) as source:
                messages = [{'role': 'user', 'content': [
                    {'type': 'image', 'image': source.convert('RGB')},
                    {'type': 'text', 'text': row['question'] + '\nAnswer using a single word or short phrase.'},
                ]}]
                inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                       return_dict=True, return_tensors='pt')
            samples.append((row['question_id'], Prompt(inputs), row['answers']))
        offset += batch.num_rows
        if len(samples) == args.requests:
            break
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['mmlu', 'textvqa'], required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--kv-dtype', choices=['auto', 'fp8'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--requests', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    import torch
    from nanovllm import LLM, SamplingParams
    from nanovllm.engine.paged_vlm_engine import PagedVisualEngine

    torch.set_num_threads(2)
    samples = load_samples(args)
    visual = args.task == 'textvqa'
    engine_class = PagedVisualEngine if visual else LLM
    engine = engine_class(args.model, tensor_parallel_size=4, enforce_eager=True,
                          max_model_len=max(2048, max(len(x[1]) for x in samples) + 16),
                          max_num_batched_tokens=2048, max_num_seqs=32,
                          long_prefill_token_threshold=256, enable_chunked_prefill=True,
                          enable_prefix_caching=True, kvcache_block_size=16, kv_cache_max_blocks=6144,
                          gpu_memory_utilization=.76, kv_cache_dtype=args.kv_dtype)
    params = SamplingParams(temperature=0, max_tokens=16 if visual else 8)
    results = []
    try:
        for start in range(0, len(samples), 32):
            batch = samples[start:start + 32]
            outputs = engine.generate([item[1] for item in batch], params, use_tqdm=False)
            assert len(outputs) == len(batch)
            for (index, _, gold), output in zip(batch, outputs):
                text = engine.tokenizer.decode(output['token_ids'], skip_special_tokens=True).strip()
                if visual:
                    prediction = text
                    score = textvqa_score(prediction, gold)
                else:
                    prediction = mmlu_prediction(text)
                    score = float(prediction == gold)
                results.append(dict(id=index, prediction=prediction, gold=gold, score=score, response=text if not visual else None,
                                    generated_tokens=len(output['token_ids'])))
            print(f'{len(results)}/{len(samples)}', flush=True)
        assert len(results) == len(samples)
        args.output.write_text(json.dumps(dict(task=args.task, model=args.model, dataset=str(args.dataset),
                                               kv_dtype=args.kv_dtype, requested=args.requests, seed=args.seed,
                                               score=sum(row['score'] for row in results) / len(results),
                                               rows=results), ensure_ascii=False, indent=2) + '\n')
    finally:
        engine.exit()


if __name__ == '__main__':
    main()
