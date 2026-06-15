# 统一的计算设备选择工具。
# GeoRT 原始代码全程硬编码 .cuda(),无法在无 NVIDIA GPU 的环境(CPU / Apple MPS)运行。
# 这里集中提供设备选择逻辑,各模块统一引用,避免散落的设备判断造成代码冗余。

import torch


def get_device():
    """按优先级自动选择计算设备:CUDA > MPS(Apple) > CPU。"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# 进程级单例,导入即确定,供全局复用。
DEVICE = get_device()
