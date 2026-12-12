from __future__ import annotations

from abc import ABCMeta, abstractmethod
from typing import Any, Self

import torch

from ..tensor_manipulation.util import gramschmidt_project, strip_components  # noqa: F401


class Hypercomplex(metaclass=ABCMeta):
    curvature: float = -1.0
    eps: float

    @property
    @abstractmethod
    def device(self) -> torch.device: ...

    @property
    @abstractmethod
    def dtype(self) -> torch.dtype: ...

    @property
    @abstractmethod
    def vector_tensor(self) -> torch.Tensor: ...

    @property
    @abstractmethod
    def imag_unit(self) -> Self: ...

    @property
    @abstractmethod
    def real(self) -> torch.Tensor: ...

    @property
    @abstractmethod
    def imag(self) -> Self: ...

    @abstractmethod
    def exp(self) -> Self: ...

    @abstractmethod
    def log(self) -> Self: ...

    @abstractmethod
    def angle(self) -> torch.Tensor: ...

    def to_vector(self, *_args: Any, **_kwargs: Any) -> Self:
        return self

    def slerp(self, other: Self, t: float | torch.Tensor) -> Self:
        return self * (~self * other) ** t

    def rotate_by(self, rotor: Self) -> Self:
        # Conjugation (~R * X) * R: maps `a` to `b` when R = (~a * b) ** 0.5,
        # and preserves norm even for non-unit rotors because ~R divides by ||R||^2.
        return (~rotor * self) * rotor

    @abstractmethod
    def norm_squared(self) -> torch.Tensor: ...

    def norm(self) -> torch.Tensor:
        return self.norm_squared().sqrt_()

    def unit(self, multiplier: float = 1.0) -> Self:
        norm = self.norm()
        if multiplier not in (0, 1):
            norm = norm.div_(multiplier).clamp_min_(self.eps)
        return self / norm

    @abstractmethod
    def to(self, *args: Any, **kwargs: Any) -> Self: ...

    @abstractmethod
    def clone(self) -> Self: ...

    @abstractmethod
    def extract(self) -> torch.Tensor: ...

    @abstractmethod
    def promote(self, tensor: torch.Tensor, *, move_dim: bool = True) -> Self: ...

    @abstractmethod
    def with_angle(self, new_angle: Self) -> Self: ...

    @abstractmethod
    def __mul__(self, other: Self | torch.Tensor | float) -> Self: ...

    @abstractmethod
    def __truediv__(self, other: Self | torch.Tensor | float) -> Self: ...

    @abstractmethod
    def __add__(self, other: Self | torch.Tensor | float) -> Self: ...

    @abstractmethod
    def __sub__(self, other: Self | torch.Tensor | float) -> Self: ...

    @abstractmethod
    def __pow__(self, t: float | Self | torch.Tensor) -> Self: ...

    @abstractmethod
    def __matmul__(self, other: Self | torch.Tensor) -> Self: ...

    @abstractmethod
    def __rmul__(self, other: float) -> Self: ...

    @abstractmethod
    def __neg__(self) -> Self: ...

    @abstractmethod
    def __invert__(self) -> Self: ...
