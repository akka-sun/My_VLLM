"""Measure warmed NCCL AllReduce latency at Qwen hidden-state payload sizes."""
import argparse
import json
import os
import statistics

import torch
from torch import distributed as dist


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hidden-size', type=int, default=5120)
    p.add_argument('--tokens', type=int, nargs='+', default=[1, 8, 256, 1501])
    args = p.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', device_id=torch.device('cuda', rank))
    rows = []
    try:
        for tokens in args.tokens:
            tensor = torch.zeros(tokens, args.hidden_size, device='cuda', dtype=torch.bfloat16)
            for _ in range(20):
                dist.all_reduce(tensor)
            torch.cuda.synchronize()
            trials = []
            for _ in range(5):
                dist.barrier(device_ids=[rank])
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(50):
                    dist.all_reduce(tensor)
                end.record()
                end.synchronize()
                measured = torch.tensor(start.elapsed_time(end) / 50, device='cuda')
                dist.all_reduce(measured, op=dist.ReduceOp.MAX)
                trials.append(measured.item())
            rows.append({'tokens': tokens, 'bytes_per_rank': tensor.numel()*tensor.element_size(),
                         'median_per_collective_ms': statistics.median(trials), 'trials_ms': trials})
        if rank == 0:
            print(json.dumps({'world_size':dist.get_world_size(),'nccl':torch.cuda.nccl.version(),
                              'p2p_disable':os.environ.get('NCCL_P2P_DISABLE'),'rows':rows}, indent=2))
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
