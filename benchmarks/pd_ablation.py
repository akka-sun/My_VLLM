"""Launch and summarize matched Nano-vLLM P/D ablations."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess

from benchmarks.prefix_fp8_matrix import PROMPT, TEXT, VISION, completed, update_progress


MARKER = "\n## P/D 逐项消融评测\n"


def jobs(output):
    for visual, (model, data) in ((False, TEXT), (True, VISION)):
        kind = 'vision' if visual else 'text'
        early = ('--visual',) if visual else ()
        batch = ('--batch', '16')
        pinned = ('--transfer-slots', '1', '--pinned-only')
        continued = ('--continuous', '--decode-capacity', '28', '--batch', '4')
        ladder = [
            ('tp4', 256, 128 if visual else 150, False, False,
             ('--gpus', '4', '--backend', 'paged-tp', '--chunked', 'on', '--concurrency', '32')
             if visual else ('--tp', '4', '--concurrency', '32', '--cache-tokenizer-length')),
            ('early-2p2d', 256, 176 if visual else 144, False, False, early + batch),
            ('pinned-2p2d', 256, 176 if visual else 144, False, False, early + batch + pinned),
            ('pinned-micro4-2p2d', 256, 176 if visual else 144, False, False,
             early + ('--batch', '4') + pinned),
            ('continuous-2p2d', 256, 176 if visual else 144, False, False, early + continued + pinned),
        ]
        if visual:
            early += ('--groups', '0', '1', '2', '3')
            continued = ('--continuous', '--decode-capacity', '12', '--batch', '4')
            ladder.append(('continuous-1p3d', 256, 88, False, False, early + continued + pinned))
        pages = 88 if visual else 144
        ladder.extend([
            ('page16', 16, pages, False, False, early + continued + pinned),
            ('prefill-prefix', 16, pages, True, False, early + continued + pinned + ('--prefill-prefix-only',)),
            ('both-prefixes', 16, pages, True, False, early + continued + pinned),
            ('fp8', 16, pages, True, True, early + continued + pinned),
        ])
        for stage, size, pages, prefix, fp8, options in ladder:
            tag = f'{kind}-{stage}'
            path = output / f'{tag}.json'
            target = path
            if stage == 'tp4':
                module = 'native_vlm_slo' if visual else 'native_slo'
                if visual:
                    target = output / f'{tag}-on.json'
            else:
                module = 'pd_slo'
                options += ('--pd-only',)
            command = [os.environ.get('NANO_PYTHON', '.venv-cuda/bin/python'),
                       '-m', f'benchmarks.{module}', '--model', model, '--dataset', data,
                       '--system-prompt-file', PROMPT, '--requests', '128', '--output-tokens', '512',
                       '--kv-page-size', str(size), '--kv-blocks', str(pages * (256 // size) * (2 if fp8 else 1)),
                       '--prefix-caching' if prefix else '--no-prefix-caching',
                       '--kv-dtype', 'fp8' if fp8 else 'auto', '--output', str(path), *options]
            yield tag, target, command


def record_summary(output, queue):
    lines = [
        '# P/D 逐项消融结果',
        '',
        '沿用长系统提示词、同一模型的 128 条样本、512-token 输出上限和 EOS。'
        '早期版本由当前代码复现 2P2D 整批、256-token 页、BF16、逐批共享内存、分块开启及前缀关闭的配置。',
        '固定微批 4 的整批组用于区分微批尺寸与连续接入。整批的在途量受分组和批大小约束，连续接入全局上限为 32。',
        '图文额外比较 2P2D 和 1P3D，同卡 KV 字节预算一致。16-token 页的切换也会改变注意力路径。',
        'SLO 采用逐请求最大 ITL ≤200 ms 且 TPOT ≤100 ms/token，额外联合口径加入 TTFT ≤5 s。',
        '',
        '| 配置 | 输出 token/s | 完整流 SLO | 完整流含 TTFT | D 内 SLO | D 内含 TTFT | D 导入 GiB |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for tag, target, _ in queue:
        if not completed(target):
            continue
        data = json.loads(target.read_text())
        run = next(iter(data['modes'].values())) if 'modes' in data else data
        rows = run['rows']
        tpot = iter(run['tpot_ms'])
        passed = strict = d_passed = d_strict = 0
        for row in rows:
            average = next(tpot) if row['output_tokens'] > 1 else 0
            hit = row['itl_max_ms'] <= 200 and average <= 100
            passed += hit
            strict += hit and row['ttft_ms'] <= 5000
            if 'd_ttft_ms' in row:
                hit_d = row['d_itl_max_ms'] <= 200 and (row['d_tpot_ms'] or 0) <= 100
                d_passed += hit_d
                d_strict += hit_d and row['d_ttft_ms'] <= 5000
        pd = 'decode_stage_slo' in run
        values = (f'{d_passed}/128', f'{d_strict}/128',
                  f"{run['imported_pages'] * data['kv_page_bytes'] * len(data['groups'][0].split(',')) / 2**30:.2f}") if pd else ('—', '—', '—')
        lines.append(f"| [{tag}]({target.name}) | {run['output_tokens_per_second']:.1f} | {passed}/128 | {strict}/128 | "
                     f"{values[0]} | {values[1]} | {values[2]} |")
    temp = output / '结果汇总.tmp'
    temp.write_text('\n'.join(lines) + '\n')
    temp.replace(output / '结果汇总.md')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    queue = list(jobs(args.output))
    progress = Path('result/四卡评测运行进展.md')
    base = progress.read_text().split(MARKER, 1)[0].rstrip() + '\n'
    status = {tag: (128, '完成') if completed(path) else (0, '等待') for tag, path, _ in queue}
    update_progress(progress, base, status, args.output, MARKER)
    record_summary(args.output, queue)
    env = dict(os.environ, OMP_NUM_THREADS='2', NCCL_P2P_DISABLE='1', TORCHDYNAMO_DISABLE='1',
               PYTHONUNBUFFERED='1')
    failed = False
    for tag, path, cmd in queue:
        if completed(path):
            continue
        status[tag] = (0, '运行中')
        update_progress(progress, base, status, args.output, MARKER)
        with (args.output / f'{tag}.log').open('a', buffering=1) as log:
            log.write(f'\n$ {shlex.join(cmd)}\n')
            with subprocess.Popen(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as child:
                seen = set()
                for line in child.stdout:
                    log.write(line)
                    if match := re.search(r'(\d+)/128 requests complete', line):
                        count = int(match[1])
                    elif match := re.search(r'batch (\d+)/(\d+) done', line):
                        seen.add(int(match[1]))
                        count = min(128, 128 * len(seen) // int(match[2]))
                    else:
                        continue
                    status[tag] = (count, '运行中')
                    update_progress(progress, base, status, args.output, MARKER)
                code = child.wait()
        success = code == 0 and completed(path)
        failed |= not success
        status[tag] = (128, '完成') if success else (status[tag][0], f'失败（退出码 {code}）')
        update_progress(progress, base, status, args.output, MARKER)
        record_summary(args.output, queue)
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
