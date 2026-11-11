from enum import Enum
from typing import Any, Self

import torch


def get_eps(
    *,
    ref: torch.Tensor | torch.dtype,
    eps: float | None = None,
    dtype_eps_multiplier: float = 1.25,
) -> float:
    if eps is not None:
        return eps
    if isinstance(ref, torch.Tensor):
        ref = ref.dtype
    return torch.finfo(ref).eps * dtype_eps_multiplier


def pass_kwargs(*args: Any, **kwargs: Any) -> dict[str, Any]:
    if args:
        if not all(isinstance(a, dict) for a in args):
            raise ValueError("Can only pass a single dict positionally")
        a0 = args[0]
        for a in args[1:]:
            a0.update(a)
        a0.update(kwargs)
        kwargs = a0
    return {k.removesuffix("_"): v for k, v in kwargs.items()}


class Blenum(Enum):
    @classmethod
    def build(cls, val: Any) -> Self:
        if not isinstance(val, (str, cls)):
            raise TypeError("Bad input type")
        return getattr(cls, val.strip().upper()) if isinstance(val, str) else val
