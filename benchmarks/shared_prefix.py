"""Common system-prefix workload options for native and official benchmarks."""
from pathlib import Path


def system_messages(system_prompt, *, visual=False):
    if system_prompt and visual:
        return [{"role": "system", "content": [{"type": "text", "text": system_prompt}]}]
    return [{'role': 'system', 'content': system_prompt}] if system_prompt else []


def add_options(parser, *, prefix_default=False, official=False):
    import argparse

    parser.add_argument('--system-prompt-file', type=Path)
    parser.add_argument('--prefix-caching', action=argparse.BooleanOptionalAction, default=prefix_default)
    parser.add_argument('--kv-dtype', choices=('auto', 'fp8'), default='auto')
    if not official:
        parser.add_argument("--kv-page-size", type=int, default=16)
    if official:
        parser.add_argument('--max-model-len', type=int, default=3072)


def read_system_prompt(args):
    return args.system_prompt_file.read_text().strip() if args.system_prompt_file else ''
