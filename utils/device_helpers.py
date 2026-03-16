import torch
import os

def get_world_size() -> int:
    return 1

def get_local_world_size() -> int:
    return 1

def get_local_rank() -> int:
    return 0

def get_group_rank() -> int:
    return 0

def is_local_master() -> bool:
    return True

def is_global_master() -> bool:
    return True

def is_distributed() -> bool:
    return False

def get_dtype(dtype_str: str) -> torch.dtype:
    if dtype_str == "bfloat16":
        return torch.bfloat16
    elif dtype_str == "float16":
        return torch.float16
    elif dtype_str == "float32":
        return torch.float32
    else:
        # Fallback to getattr if it's a standard torch type string
        try:
            return getattr(torch, dtype_str)
        except AttributeError:
             return torch.float32
