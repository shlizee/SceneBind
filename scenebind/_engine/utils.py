#!/usr/bin/env python3
"""Shared utilities: DDP, seeding, LR scheduling, logging."""

import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def setup_ddp():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
        torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank, True
    return 0, 1, 0, False


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main(rank):
    return rank == 0


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_cosine_lr(step, warmup_steps, total_steps, peak_lr):
    """Linear warmup then cosine decay."""
    if step < warmup_steps:
        return peak_lr * step / max(warmup_steps, 1)
    if total_steps is None:
        return peak_lr
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return peak_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


class Logger:
    """Logger that tees all stdout to a log file.

    All print() output is captured to the log file automatically.
    Call log.clean() to start fresh (deletes old log and reopens).
    """

    def __init__(self, log_path, rank=0, truncate=False):
        self.log_path = Path(log_path)
        self.rank = rank
        self._original_stdout = None
        if is_main(rank):
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            if truncate and self.log_path.exists():
                self.log_path.unlink()
            self._original_stdout = sys.stdout
            self._start_tee()

    def _start_tee(self):
        """Start tee-ing stdout to log file."""
        sys.stdout = _TeeWriter(self._original_stdout, self.log_path)

    def __call__(self, msg):
        if is_main(self.rank):
            print(msg)

    def close(self):
        """Restore original stdout and close log file."""
        if self._original_stdout is not None:
            if isinstance(sys.stdout, _TeeWriter):
                sys.stdout.close_file()
            sys.stdout = self._original_stdout
            self._original_stdout = None


class _TeeWriter:
    """Writes to both terminal and log file simultaneously."""

    def __init__(self, terminal, log_path):
        self.terminal = terminal
        self._log_file = open(log_path, "a")

    def write(self, msg):
        self.terminal.write(msg)
        self._log_file.write(msg)
        self._log_file.flush()

    def flush(self):
        self.terminal.flush()
        self._log_file.flush()

    def close_file(self):
        self._log_file.close()


def save_config(args, save_dir):
    """Save args as config.json to the checkpoint directory."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    for k, v in config.items():
        if isinstance(v, Path):
            config[k] = str(v)
    config_path = save_dir / "config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2, default=str)
    print(f"Config saved → {config_path}")
    return config_path
