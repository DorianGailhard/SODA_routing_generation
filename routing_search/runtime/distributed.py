"""Rank discovery and CUDA device setup for torchrun and Slurm."""

import os
from dataclasses import dataclass
from datetime import timedelta

import torch as th
import torch.distributed as dist


# ===========================================================================
# Launcher configuration
# ===========================================================================

@dataclass(frozen=True)
class DistributedRuntime:
    rank: int
    world_size: int
    device: str


def initialize_distributed(cfg):
    if "RANK" in os.environ and "LOCAL_RANK" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
    elif "SLURM_PROCID" in os.environ:
        rank = int(os.environ["SLURM_PROCID"])
        local_rank = int(os.environ.get("SLURM_LOCALID", 0))
        world_size = int(os.environ.get("SLURM_NTASKS", 1))
    else:
        rank, local_rank, world_size = 0, 0, 1
    if cfg.debugging:
        os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    if not th.cuda.is_available():
        raise RuntimeError("Routing experiments require a CUDA device")
    visible_devices = th.cuda.device_count()
    slurm_task = any(
        variable in os.environ
        for variable in ("SLURM_PROCID", "SLURM_LOCALID", "SLURM_STEP_ID")
    )
    # A Slurm task assigned one GPU sees that device as cuda:0 on every rank.
    device_rank = 0 if visible_devices == 1 and slurm_task else local_rank
    if device_rank < 0 or device_rank >= visible_devices:
        raise RuntimeError(
            f"Local rank {local_rank} cannot address {visible_devices} CUDA devices"
        )
    th.cuda.set_device(device_rank)
    if world_size > 1:
        print(
            f"Initializing rank {rank}/{world_size} on cuda:{device_rank}", flush=True
        )
        dist.init_process_group(
            backend="nccl",
            rank=rank,
            world_size=world_size,
            init_method="env://",
            # Keep long collections from triggering the NCCL watchdog.
            timeout=timedelta(days=365),
        )
    th.set_num_threads(1)
    try:
        th.set_num_interop_threads(1)
    except RuntimeError:
        pass
    return DistributedRuntime(rank, world_size, f"cuda:{device_rank}")
