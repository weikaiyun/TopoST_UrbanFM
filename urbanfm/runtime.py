"""进程、设备、日志与可复现性初始化。

CLI 按固定顺序调用这些函数：初始化设备/进程组、合并配置、初始化日志、执行任务，
最后销毁进程组。显式完成初始化可避免“仅导入模块”就改变全局进程或信号状态。
"""

from __future__ import annotations

import logging
import os
import random
import signal
import subprocess
import sys
from pathlib import Path
from types import FrameType
from typing import Callable, Sequence

import numpy as np
import torch
import torch.distributed as dist


def is_main_process() -> bool:
    """判断当前进程是否负责日志、检查点和用户可见输出。"""

    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


def seed_everything(seed: int) -> None:
    """设置训练流水线使用的 Python、NumPy 和 Torch 随机种子。

    关闭 cuDNN benchmark，并要求 cuDNN 使用确定性算法。这能提高固定软硬件环境
    下的复现性，但 PyTorch 不保证跨 GPU 架构或跨分布式进程数的逐位一致。
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_free_gpus(memory_threshold: int = 1024 * 48) -> list[int]:
    """返回显存占用不超过 ``memory_threshold`` MiB 的 GPU 编号。

    通过 ``nvidia-smi`` 只读查询，不改变 CUDA 状态；命令不存在或查询失败时返回
    空列表，使上层可以安全回退到 CPU。
    """

    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        print(f"Error while trying to get GPU info: {error}")
        return []

    devices: list[int] = []
    for line in output.strip().splitlines():
        gpu_id, memory_used = (part.strip() for part in line.split(",", maxsplit=1))
        if int(memory_used) <= memory_threshold:
            devices.append(int(gpu_id))
    return devices


def initialize_distributed() -> int | None:
    """存在 ``LOCAL_RANK`` 时初始化 torchrun 的 NCCL 进程组。

    ``torchrun`` 为每个进程提供一个本地 rank；每个进程先绑定对应 CUDA 设备，
    再创建 NCCL 进程组。
    """

    if "LOCAL_RANK" not in os.environ:
        return None
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return local_rank


def _requested_device_ids(value: int | Sequence[int] | None) -> list[int]:
    """统一 argparse 产生的单个设备编号或设备列表表示。"""

    if value is None:
        return []
    if isinstance(value, int):
        return [] if value == 0 else [value]
    return list(value)


def initialize_device(args):
    """配置 CPU、单 GPU、DataParallel 或 torchrun/DDP 运行方式。

    选择优先级是确定的：torchrun 环境优先使用 DDP；禁用多 GPU 或 CUDA 不可用时
    使用 CPU；否则要求全部目标 GPU 通过显存可用性检查。最终决定写入 ``args``，
    供后续模型构造使用。
    """

    local_rank = initialize_distributed()
    if local_rank is not None:
        # DDP 中每个进程只绑定一个设备，并构造一份模型副本。
        args.device = torch.device(f"cuda:{local_rank}")
        args.local_rank = local_rank
        args.distributed = True
        return args

    if not args.use_multi_gpu or not torch.cuda.is_available():
        print("No GPUs found. Using CPU.")
        args.device = torch.device("cpu")
        args.distributed = False
        return args

    free_gpus = get_free_gpus()
    requested_ids = _requested_device_ids(args.device_ids)
    if not free_gpus or (requested_ids and not set(requested_ids).issubset(free_gpus)):
        print("No free GPUs or No free target GPUs found. Using CPU.")
        args.device = torch.device("cpu")
        args.distributed = False
        return args

    if requested_ids:
        # DataParallel 使用第一个目标 GPU 作为输出设备。
        args.device_ids = requested_ids
        args.device = torch.device("cuda", requested_ids[0])
    else:
        args.device_ids = free_gpus
        args.device = torch.device("cuda", free_gpus[0])
    args.distributed = False
    return args


def initialize_logging(args):
    """为 rank 0 添加文件/标准输出处理器，并静默其他工作进程。

    首先清空既有 handler，保证测试或 notebook 在同一 Python 进程中多次初始化时
    不会重复输出日志。所有引擎都会收到配置命名空间，因此 logger 直接挂到
    ``args`` 上。
    """

    logger = logging.getLogger("urbanfm")
    logger.handlers.clear()
    logger.propagate = False

    if is_main_process():
        logger.setLevel(logging.INFO)
        log_path = Path(args.saving_path) / "record.log"
        formatter = logging.Formatter("%(asctime)s - %(message)s")
        file_handler = logging.FileHandler(log_path)
        stream_handler = logging.StreamHandler(sys.stdout)
        for handler in (file_handler, stream_handler):
            handler.setLevel(logging.INFO)
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        logger.info("logger name:%s", log_path)
    else:
        logger.setLevel(logging.CRITICAL)

    args.logger = logger
    return args


def cleanup_distributed() -> None:
    """销毁已初始化的分布式进程组；未初始化时不执行操作。"""

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def default_signal_handler(signum: int, _frame: FrameType | None = None) -> None:
    """收到 SIGINT/SIGTERM 后释放 CUDA 缓存并终止程序。"""

    print(f"Received signal {signum}. Cleaning up...")
    torch.cuda.empty_cache()
    raise SystemExit(0)


def register_signal_handlers(
    handler: Callable[[int, FrameType | None], None] = default_signal_handler,
) -> None:
    """仅在 CLI 中显式注册退出信号处理器，不在导入时注册。

    这样把包当作库使用或进行测试发现时，不会产生修改全局信号处理器的副作用。
    """

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)
