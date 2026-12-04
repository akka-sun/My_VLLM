"""Run the matched 128-request prefix/FP8 matrix serially on four GPUs."""
import argparse
from datetime import datetime
import gzip
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
from zoneinfo import ZoneInfo


TEXT = ('../models/Qwen--Qwen3-14B', '../datasets/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json')
VISION = ('../models/Qwen--Qwen3-VL-8B-Instruct', '../datasets/textvqa/data/validation-00000-of-00003.parquet')
PROMPT = 'benchmarks/prompts/shared_system.txt'
MATRIX = (
    ('text-tp4', 'native_slo', False, 150, ('--tp', '4', '--concurrency', '32', '--cache-tokenizer-length')),
    ('vision-tp4', 'native_vlm_slo', True, 128, ('--gpus', '4', '--concurrency', '32',
                                               '--backend', 'paged-tp', '--chunked', 'on')),
    ('text-pd-batch', 'pd_slo', False, 144, ('--pd-only', '--batch', '16')),
    ('text-pd-continuous', 'pd_slo', False, 144, ('--pd-only', '--batch', '4', '--continuous',
                                                 '--transfer-slots', '1', '--pinned-only', '--decode-capacity', '28')),
    ('vision-pd-batch', 'pd_slo', True, 88, ('--visual', '--groups', '0', '1', '2', '3', '--pd-only',
                                           '--batch', '8', '--transfer-slots', '1', '--pinned-only')),
    ('vision-pd-continuous', 'pd_slo', True, 88, ('--visual', '--groups', '0', '1', '2', '3', '--pd-only',
                                                '--batch', '4', '--continuous', '--transfer-slots', '1',
                                                '--pinned-only', '--decode-capacity', '12')),
    ('text-official', 'vllm_pd_slo', False, 144, ('--batch', '16')),
    ('vision-official', 'vllm_pd_slo', True, 88, ('--visual', '--groups', '0', '1', '2', '3', '--batch', '8')),
)
MODES = ('bf16-off', 'bf16-prefix', 'fp8-prefix')
MARKER = '\n## 长系统提示词与 FP8 KV 评测\n'


def commands(output, nano_page_size=256, *, native_only=False):
    for name, module, visual, pages, args in MATRIX:
        official = module == 'vllm_pd_slo'
        if official and native_only:
            continue
        model, dataset = VISION if visual else TEXT
        for mode in MODES:
            fp8 = mode.startswith('fp8')
            # Fixed physical KV allocation for each topology, rounded in
            # Nano pages. Official pages contain 1/16 as many tokens.
            blocks = pages * (2 if fp8 else 1) * (16 if official else 256 // nano_page_size)
            key = f'{name}-{mode}'
            destination = output / f'{key}.json'
            target = destination.with_name(f'{key}-on.json') if module == 'native_vlm_slo' else destination
            cmd = ['../.venv-vllm/bin/python' if official else '.venv-cuda/bin/python',
                   '-m', f'benchmarks.{module}', '--model', model, '--dataset', dataset,
                   '--requests', '128', '--output-tokens', '512', '--system-prompt-file', PROMPT,
                   '--no-prefix-caching' if mode == 'bf16-off' else '--prefix-caching',
                   '--kv-dtype', 'fp8' if fp8 else 'auto',
                   '--kv-pages' if official else '--kv-blocks', str(blocks),
                   '--output', str(destination), *args]
            if official:
                cmd.extend(('--max-model-len', '4096'))
            else:
                cmd.extend(('--kv-page-size', str(nano_page_size)))
            batch = int(args[args.index('--batch') + 1]) if '--batch' in args else None
            yield key, target, cmd, batch, official


def completed(path):
    archive = path.with_suffix('.json.gz')
    try:
        if path.exists():
            data = json.loads(path.read_text())
        elif archive.exists():
            with gzip.open(archive, 'rt') as stream:
                data = json.load(stream)
        else:
            return False
    except (json.JSONDecodeError, EOFError, gzip.BadGzipFile):
        return False
    return data.get('requests') == 128 and all(run['requests'] == 128 for run in data.get('modes', {}).values())


def update_progress(path, base, status, output, marker=MARKER):
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M:%S')
    done = sum(state == '完成' for _, state in status.values())
    rows = [f'| {key} | {count}/128 | {state} |' for key, (count, state) in status.items()]
    summary = (f'\n更新于 {stamp}（北京时间）。每组 128 条、全局并发上限 32、输出上限 512 token。\n\n'
               f'已完成 {done}/{len(status)} 组，确认完成 {sum(n for n, _ in status.values())} 次请求。\n\n'
               '| 配置 | 已完成请求 | 状态 |\n| --- | ---: | --- |\n' + '\n'.join(rows)
               + f'\n\n[本轮原始结果与运行日志](raw/{output.name}/)\n')
    temp = path.with_suffix('.tmp')
    temp.write_text(base + marker + summary)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--match', default='.*', help='Run configurations matching this regex')
    parser.add_argument('--nano-page-size', type=int, choices=(16, 256), default=256)
    parser.add_argument('--native-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    progress = Path('result/四卡评测运行进展.md')
    marker = MARKER if args.nano_page_size == 256 else "\n## Nano-vLLM 16-token KV 页复测\n"
    base = progress.read_text().split(marker, 1)[0].rstrip() + "\n"
    jobs = list(commands(args.output, args.nano_page_size, native_only=args.native_only))
    status = {key: (128, '完成') if completed(target) else (0, '等待') for key, target, *_ in jobs}
    env = dict(os.environ, OMP_NUM_THREADS='2', NCCL_P2P_DISABLE='1', TORCHDYNAMO_DISABLE='1',
               VLLM_USE_V1='1', VLLM_WORKER_MULTIPROC_METHOD='spawn', PYTHONUNBUFFERED='1')
    official_env = env | {
        'PYTHONPATH': os.pathsep.join(str(Path(p).resolve()) for p in
                                    ('../runs/vllm-vlm-reference/overlay', '../runs/vllm-pd/deps', '.')),
        'PATH': os.pathsep.join((str(Path('../.venv-vllm/bin').resolve()), env.get('PATH', ''))),
    }
    official_env.setdefault('MAX_JOBS', '4')
    batch_pattern = re.compile(r'batch (\d+)/(\d+) (?:done|complete)')
    request_pattern = re.compile(r'(\d+)/128 requests complete')
    update_progress(progress, base, status, args.output, marker)
    failed = False
    for key, target, cmd, batch, official in jobs:
        if not re.search(args.match, key) or completed(target):
            continue
        print(key, flush=True)
        status[key] = (0, '运行中')
        update_progress(progress, base, status, args.output, marker)
        seen_batches = set()
        with (args.output / f'{key}.log').open('a', buffering=1) as log:
            log.write(f'\n$ {shlex.join(cmd)}\n')
            with subprocess.Popen(cmd, env=official_env if official else env, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as run:
                for line in run.stdout:
                    log.write(line)
                    previous = status[key]
                    if batch and (match := batch_pattern.search(line)):
                        seen_batches.add(int(match[1]))
                        status[key] = (min(len(seen_batches) * batch, 128), '运行中')
                    elif match := request_pattern.search(line):
                        status[key] = (int(match[1]), '运行中')
                    if previous != status[key]:
                        update_progress(progress, base, status, args.output, marker)
                code = run.wait()
        status[key] = (128, '完成') if code == 0 and completed(target) else (status[key][0], f'失败（退出码 {code}）')
        update_progress(progress, base, status, args.output, marker)
        failed |= status[key][1] != '完成'
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
