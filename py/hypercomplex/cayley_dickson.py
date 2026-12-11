from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, NamedTuple, Self

import torch

from ..utils import get_eps
from .base import Hypercomplex

if TYPE_CHECKING:
    from collections.abc import Callable


class CayleyTable(NamedTuple):
    permuted_signs: torch.Tensor
    indices: torch.Tensor
    left_signs: torch.Tensor

    @classmethod
    def build(
        cls,
        dim: int,
        *,
        curvature: float = -1.0,
        dtype: torch.dtype = torch.float32,
        indice_dtype: torch.dtype = torch.int32,
        device: str | torch.device = "cpu",
    ) -> Self:
        signs = cls.build_signs(
            dim=dim,
            curvature=curvature,
            dtype=dtype,
            device=device,
        )
        indices = cls.build_indices(
            dim=dim,
            device=device,
            dtype=indice_dtype,
        )
        i_indices = torch.arange(
            dim,
            device=indices.device,
            dtype=indices.dtype,
        ).unsqueeze(1)
        j_indices = i_indices.transpose(0, 1)
        permuted_signs = signs[i_indices, indices]
        left_signs = signs[indices, j_indices]
        return cls(
            permuted_signs=permuted_signs,
            indices=indices,
            left_signs=left_signs,
        )

    def to(
        self,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        if device is None and dtype is None:
            return self
        return self._replace(
            permuted_signs=self.permuted_signs.to(device=device, dtype=dtype),
            indices=self.indices.to(device=device),
            left_signs=self.left_signs.to(device=device, dtype=dtype),
        )

    @staticmethod
    def build_signs(
        dim: int,
        *,
        curvature: float = -1.0,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        # Standard basis: Identity matrix of shape [D, D]
        # Row i is the unit vector e_i
        eye = torch.eye(dim, device=device, dtype=dtype)

        # Temporary recursive multiplier just for generating the table once
        def _rec_mul(a, b):
            if a.shape[-1] == 1:
                return a * b
            h = a.shape[-1] // 2
            a1, a2 = a[..., :h], a[..., h:]
            b1, b2 = b[..., :h], b[..., h:]
            c_b2 = torch.cat([b2[..., :1], -b2[..., 1:]], dim=-1)
            c_b1 = torch.cat([b1[..., :1], -b1[..., 1:]], dim=-1)

            left = _rec_mul(a1, b1)
            gamma = curvature if h >= 2 or dim == 2 else -abs(curvature)
            adjustment = _rec_mul(c_b2, a2)
            if abs(gamma) not in (1.0, 0.0):
                left += adjustment.mul_(gamma)
            elif gamma == 1.0:
                left += adjustment
            elif gamma == -1.0:
                left -= adjustment
            right = _rec_mul(b2, a1).add_(_rec_mul(a2, c_b1))
            return torch.cat((left, right), dim=-1)

        signs = torch.empty((dim, dim), device=device, dtype=dtype)
        for i in range(dim):
            for j in range(dim):
                # Multiply basis vectors e_i and e_j
                prod = _rec_mul(eye[i : i + 1], eye[j : j + 1]).squeeze()
                # The output index is ALWAYS bitwise XOR!
                signs[i, j] = prod[i ^ j].item()

        return signs

    @staticmethod
    def build_indices(
        dim: int,
        *,
        dtype: torch.dtype = torch.int32,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        i = torch.arange(dim, device=device, dtype=dtype)
        return i.unsqueeze(0) ^ i.unsqueeze(1)


_CAYLEY_TABLES: dict[tuple[int, float], CayleyTable] = {}


def get_cayley_table(
    dim: int,
    *,
    curvature: float = -1.0,
    build_dtype: torch.dtype = torch.float32,
    build_device: str | torch.device = "cpu",
) -> CayleyTable:
    key = (dim, curvature)
    table = _CAYLEY_TABLES.get(key)
    if table is not None:
        return table
    table = CayleyTable.build(
        dim=dim,
        curvature=curvature,
        device=build_device,
        dtype=build_dtype,
    )
    _CAYLEY_TABLES[key] = table
    return table


class CayleyDicksonHypercomplex(Hypercomplex):
    tensor: torch.Tensor
    target_dim: int
    original_size: int

    def __init__(
        self,
        tensor: torch.Tensor,
        *,
        target_dim: int = -1,
        move_dim: bool = True,
        curvature: float = -1.0,
        eps: float | None = None,
    ):
        if target_dim < 0:
            target_dim = tensor.ndim + target_dim
        num_dim = tensor.shape[target_dim if move_dim else -1]
        self.original_size = num_dim
        if num_dim < 2 or num_dim & (num_dim - 1):
            raise ValueError("Target dimension size must be a power of 2")
        self.tensor = (
            tensor
            if target_dim == tensor.ndim - 1 or not move_dim
            else tensor.movedim(target_dim, -1)
        )
        self.target_dim = target_dim
        self.curvature = curvature
        self.eps = get_eps(ref=tensor, eps=eps)

    def promote(self, tensor: torch.Tensor, *, move_dim: bool = True) -> Self:
        tshp, shp = tensor.shape, self.tensor.shape
        td = self.target_dim
        if (
            tensor.ndim != self.tensor.ndim
            or (not move_dim and tshp != shp)
            or (
                move_dim
                and (
                    tshp[:td] != shp[:td]
                    or tshp[td] != shp[-1]
                    or tshp[td + 1 :] != shp[td:-1]
                )
            )
        ):
            raise ValueError("Incompatible shape for promotion")
        return self.__class__(
            tensor,
            target_dim=self.target_dim,
            move_dim=move_dim,
            eps=self.eps,
            curvature=self.curvature,
        )

    @property
    def device(self) -> torch.device:
        return self.tensor.device

    @property
    def dtype(self) -> torch.dtype:
        return self.tensor.dtype

    @property
    def size(self) -> int:
        return self.tensor.shape[-1]

    @property
    def vector_tensor(self) -> torch.Tensor:
        return self.tensor

    @property
    def is_embedded(self) -> bool:
        return self.size != self.original_size

    @property
    def real(self) -> torch.Tensor:
        return self.tensor[..., :1]

    @property
    def imag(self) -> Self:
        tensor = self.tensor.clone()
        tensor[..., 0] = 0
        return self.clone(tensor)

    @property
    def imag_unit(self) -> Self:
        unit = torch.zeros_like(self.vector_tensor)
        unit[..., 1] = 1.0
        return self.clone(unit)

    @property
    def cayley_table(self) -> CayleyTable:
        return self._get_cayley_table()

    def _get_cayley_table(
        self,
        *,
        x: torch.Tensor | None = None,
        size: int | None = None,
    ) -> CayleyTable:
        x = self._get_tensor(x)
        size = x.shape[-1] if size is None else size
        return get_cayley_table(dim=size, curvature=self.curvature).to(
            device=x.device,
            dtype=x.dtype,
        )

    def embed(
        self,
        *,
        target_dim: int | None = None,
        real_anchor: float | torch.Tensor = 0.0,
    ) -> Self:
        if self.is_embedded:
            raise ValueError("Already embedded")
        size = self.size
        target_size = 1 << size.bit_length()
        new_tensor = self.tensor.new_zeros((*self.tensor.shape[:-1], target_size))
        new_tensor[..., 1 : 1 + size] = self.tensor
        self.tensor = new_tensor
        if isinstance(real_anchor, float) and real_anchor == 0:
            return self
        if isinstance(real_anchor, torch.Tensor):
            if target_dim is not None:
                real_anchor = real_anchor.movedim(target_dim, -1)
            real_anchor = real_anchor[..., 0].to(new_tensor)
        self.tensor[..., 0] += real_anchor
        return self

    def _maybe_fold_embedded(self) -> torch.Tensor:
        if not self.is_embedded:
            return self.tensor
        tensor = self.tensor
        size, slots = self.original_size, self.size

        offset = 1 + size
        active = tensor[..., 1:offset].clone()
        n_overflow = slots - offset
        if n_overflow < 1:
            return active

        overflow = tensor[..., offset:]
        for i in range(n_overflow):
            active[..., i % size] += overflow[..., i]
        return active

    def extract(self) -> torch.Tensor:
        tensor = self._maybe_fold_embedded()
        return (
            tensor
            if self.target_dim == tensor.ndim - 1
            else tensor.movedim(-1, self.target_dim)
        )

    def clone(self, x: torch.Tensor | None = None) -> Self:
        x = self.tensor.clone() if x is None else x
        obj = self.__new__(self.__class__)
        obj.tensor = x
        obj.target_dim = self.target_dim
        obj.curvature = self.curvature
        obj.original_size = self.original_size
        obj.eps = self.eps
        return obj

    def to(self, *args: Any, **kwargs: Any) -> Self:
        return self.clone(self.tensor.to(*args, **kwargs))

    def _get_tensor(self, x: torch.Tensor | Self | None = None) -> torch.Tensor:
        return (
            self.tensor
            if x is None
            else (x if isinstance(x, torch.Tensor) else x.tensor)
        )

    def conj(self, x: torch.Tensor | None = None) -> torch.Tensor:
        x = self._get_tensor(x)
        size = x.shape[-1]
        if size == 1:
            return x
        result = -x
        result[..., 0] = x[..., 0]
        return result

    def _signed_norm_squared(self, x: torch.Tensor | None = None) -> torch.Tensor:
        x = self._get_tensor(x)
        size = x.shape[-1]
        sq = x.square()
        if self.curvature == -1.0 or size <= 2:
            return sq.sum(dim=-1, keepdim=True)
        # In x * conj(x), basis element e_k (k >= 1) contributes -e_k^2 = -signs[k, k].
        table = self._get_cayley_table(x=x, size=size)
        metric = -table.permuted_signs[:, 0]
        metric[0] = 1.0
        return (sq * metric).sum(dim=-1, keepdim=True)

    def norm_squared(self, x: torch.Tensor | None = None) -> torch.Tensor:
        n2 = self._signed_norm_squared(x)
        if self.curvature != -1.0:
            n2 = n2.abs_()
        return n2.clamp_min_(self.eps)

    def inverse(self, x: torch.Tensor | None = None) -> torch.Tensor:
        x = self._get_tensor(x)
        raw_n2 = self._signed_norm_squared(x)
        if self.curvature != -1.0:
            sign = torch.where(raw_n2 >= 0, 1.0, -1.0)
            norm_squared = raw_n2.abs().clamp_min_(self.eps).mul_(sign)
        else:
            norm_squared = raw_n2.clamp_min_(self.eps)
        result = self.conj(x)
        return result.div_(norm_squared) if result is not x else result / norm_squared

    def multiply(self, x: torch.Tensor | None, y: torch.Tensor | Self) -> torch.Tensor:
        x = self._get_tensor(x)
        y = self._get_tensor(y)
        if y.ndim == 0:
            return x * y
        xsize, ysize = x.shape[-1], y.shape[-1]

        if xsize == 1 or ysize == 1:
            return x * y

        table = self._get_cayley_table(x=x, size=xsize)
        m_y = y[..., table.indices].mul_(table.permuted_signs)
        return (x.unsqueeze(-2) @ m_y).squeeze(-2)

    def divide(
        self,
        x: torch.Tensor | Self | None,
        y: torch.Tensor | Self,
    ) -> torch.Tensor:
        return self.multiply(x, self.inverse(self._get_tensor(y)))

    def _decompose_signed(
        self,
        x: torch.Tensor | Self | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self._get_tensor(x)
        real, imag = x[..., :1], x[..., 1:]
        size = x.shape[-1]
        if self.curvature == -1.0 or size <= 2:
            r_im, imag_dir = self.decompose(x)[1:]
            return real, r_im, imag_dir, torch.ones_like(real)

        table = self._get_cayley_table(x=x, size=size)
        # -e_k^2 for k >= 1: +1 if elliptic (e_k^2 == -1), -1 if hyperbolic (e_k^2 == +1)
        metric = -table.permuted_signs[1:, 0]
        q = (imag.square() * metric).sum(dim=-1, keepdim=True)

        tol = self.eps * 10.0
        euc_norm = torch.linalg.norm(imag, dim=-1, keepdim=True)
        is_zero_imag = euc_norm < tol
        is_elliptic = q > tol
        is_hyperbolic = q < -tol
        is_null = (is_elliptic | is_hyperbolic).bitwise_or_(is_zero_imag).bitwise_not_()

        r_im = torch.where(
            is_elliptic | is_hyperbolic,
            q.abs().sqrt().clamp_min(self.eps),
            0.0,
        )
        fallback_dir = torch.zeros_like(imag)
        fallback_dir[..., :1] = 1.0  # e_1^2 == -1 even when positive curvature
        imag_dir = torch.where(
            is_zero_imag,
            fallback_dir,
            torch.where(is_null, imag, imag / r_im.clamp_min(self.eps)),
        )
        # sign: +1 elliptic/zero, -1 hyperbolic, 0 non-zero null
        imag_sign = torch.where(
            is_hyperbolic,
            -1.0,
            torch.where(is_null, 0.0, 1.0),
        )
        return real, r_im, imag_dir, imag_sign

    def decompose(
        self,
        x: torch.Tensor | Self | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self._get_tensor(x)
        real, imag = x[..., :1], x[..., 1:]

        raw_imag_norm = torch.linalg.norm(imag, dim=-1, keepdim=True)
        is_zero_imag = raw_imag_norm < (self.eps * 10.0)

        fallback_dir = torch.zeros_like(imag)
        fallback_dir[..., :1] = 1.0

        normal_dir = imag / raw_imag_norm.masked_fill(is_zero_imag, self.eps)
        imag_dir = torch.where(is_zero_imag, fallback_dir, normal_dir)

        return real, raw_imag_norm, imag_dir

    def centered(
        self,
        *,
        strength: float = 1.0,
        dim: tuple[int, ...] | int | None = None,
    ) -> Self:
        if strength == 0.0:
            return self
        if dim is None:
            dim = tuple(range(1 if self.tensor.ndim > 2 else 0, self.tensor.ndim - 1))
        if not dim and dim != 0:
            return self

        mean_vec = self.tensor.mean(dim=dim, keepdim=True)
        if strength != 1.0:
            mean_vec = mean_vec * strength
        return self.clone(self.tensor - mean_vec)

    def normalize_std(
        self,
        *,
        strength: float = 1.0,
        dim: tuple[int, ...] | int | None = None,
    ) -> Self:
        if strength == 0.0:
            return self
        if dim is None:
            dim = tuple(range(1 if self.tensor.ndim > 2 else 0, self.tensor.ndim - 1))
        if not dim and dim != 0:
            return self

        mean_vec = self.tensor.mean(dim=dim, keepdim=True)
        diff = self.tensor - mean_vec
        var = diff.square().sum(dim=-1, keepdim=True).mean(dim=dim, keepdim=True)
        std = var.sqrt_().clamp_min_(self.eps)

        scale = std.pow_(-strength)
        new_tensor = diff.mul_(scale).add_(mean_vec)
        return self.clone(new_tensor)

    # For reference.
    def hyper_exp(self, x: torch.Tensor | Self | None = None) -> torch.Tensor:
        real, imag_norm, imag_dir = self.decompose(x)
        exp_real = real.exp()
        out_real = exp_real * imag_norm.cos()
        out_imag = imag_dir.mul_(imag_norm.sin_()).mul_(exp_real)
        return torch.cat((out_real, out_imag), dim=-1)

    # For reference.
    def hyper_sin(self, x: torch.Tensor | Self | None = None) -> torch.Tensor:
        real, imag_norm, imag_dir = self.decompose(x)
        out_real = real.sin().mul_(imag_norm.cosh())
        out_imag = imag_dir.mul_(real.cos().mul_(imag_norm.sinh_()))
        return torch.cat((out_real, out_imag), dim=-1)

    def angle(self) -> torch.Tensor:
        real, imag_norm = self.decompose()[:2]
        return torch.atan2(imag_norm, real)

    def with_angle(self, new_angle: torch.Tensor) -> Self:
        if self.curvature == -1.0 or self.size <= 2:
            imag_dir = self.decompose()[-1]
            new_real = new_angle.cos()
            new_imag = imag_dir * new_angle.sin_()
            return self.clone(torch.cat((new_real, new_imag), dim=-1))

        imag_dir, imag_sign = self._decompose_signed()[-2:]
        is_hyper = imag_sign < -0.5
        is_null = imag_sign.abs() < 0.5
        new_real = torch.where(
            is_hyper,
            new_angle.cosh(),
            torch.where(is_null, 1.0, new_angle.cos()),
        )
        new_im_mag = torch.where(
            is_hyper,
            new_angle.sinh(),
            torch.where(is_null, new_angle, new_angle.sin()),
        )
        return self.clone(torch.cat((new_real, imag_dir * new_im_mag), dim=-1))

    def apply(
        self,
        x: torch.Tensor | Self | None = None,
        *args: Any,
        op: Callable[..., torch.Tensor],
        **kwargs: Any,
    ) -> torch.Tensor:
        if "op_" in kwargs:
            kwargs["op"] = kwargs.pop("op_")
        if self.curvature == -1.0 or self._get_tensor(x).shape[-1] <= 2:
            real, imag_norm, imag_dir = self.decompose(x)
            w = op(torch.complex(real, imag_norm), *args, **kwargs)
            return torch.cat((w.real, imag_dir.mul_(w.imag)), dim=-1)

        real, r_im, imag_dir, imag_sign = self._decompose_signed(x)
        is_hyper = imag_sign < -0.5
        is_null = imag_sign.abs() < 0.5

        # Elliptic (and zero-imag fallback along e_1)
        w_ell = op(torch.complex(real, r_im), *args, **kwargs)
        out_real, out_imag = w_ell.real, w_ell.imag

        if is_hyper.any():
            lam = torch.stack((real + r_im, real - r_im), dim=0)
            w_hyp = op(lam, *args, **kwargs)
            hyp_real = (w_hyp[0] + w_hyp[1]).mul_(0.5)
            hyp_imag = (w_hyp[0] - w_hyp[1]).mul_(0.5)
            out_real = torch.where(is_hyper, hyp_real, out_real)
            out_imag = torch.where(is_hyper, hyp_imag, out_imag)

        if is_null.any():
            # Dual-number evaluation f(a + u) = f(a) + f'(a) * u via complex step
            h = max(self.eps, 1e-4)
            w_null = op(torch.complex(real, torch.full_like(real, h)), *args, **kwargs)
            out_real = torch.where(is_null, w_null.real, out_real)
            out_imag = torch.where(is_null, w_null.imag / h, out_imag)

        return torch.cat((out_real, imag_dir.mul_(out_imag)), dim=-1)

    def _hyper_pow(
        self,
        x: torch.Tensor | Self | None,
        y: torch.Tensor | Self | float,
    ) -> torch.Tensor:
        if isinstance(y, (float, int)):
            is_nonneg_int = float(y).is_integer() and y >= 0
            if (
                self.curvature == -1.0
                or self._get_tensor(x).shape[-1] <= 2
                or is_nonneg_int
            ):
                return self.apply(x, y, op=torch.pow)
            real, r_im, imag_dir, imag_sign = self._decompose_signed(x)
            is_hyper_neg = (imag_sign < -0.5).bitwise_and_((real - r_im) <= self.eps)
            out = self.apply(
                torch.where(is_hyper_neg, 1.0, self._get_tensor(x)),
                y,
                op=torch.pow,
            )
            if is_hyper_neg.any():
                theta = torch.atan2(r_im, real).mul_(y)
                r = (
                    real.square()
                    .add_(r_im.square())
                    .sqrt_()
                    .clamp_min_(self.eps)
                    .pow_(y)
                )
                fb = torch.cat(
                    (
                        theta.cos().mul_(r),
                        imag_dir * theta.sin_().mul_(r),
                    ),
                    dim=-1,
                )
                out = torch.where(is_hyper_neg, fb, out)
            return out
        if isinstance(y, torch.Tensor):
            if y.ndim == 0 or y.numel() == 1:
                return self.apply(x, y.reshape(()), op=torch.pow)
            if (
                y.ndim > self.target_dim
                and y.shape[self.target_dim] == 1
                and self.target_dim != y.ndim - 1
            ):
                y = y.movedim(self.target_dim, -1)
        ln_x = self.apply(x, op=torch.log)
        prod = self.multiply(ln_x, y)
        return self.apply(prod, op=torch.exp)

    def exp(self) -> Self:
        return self.clone(self.apply(op=torch.exp))

    def log(self) -> Self:
        return self.clone(self.apply(op=torch.log))

    def wedge(self, other: Self) -> Self:
        return (self * other - other * self) * 0.5

    def dot(self, other: Self) -> torch.Tensor:
        if self.curvature == -1.0 or self.size <= 2:
            return (self.tensor * other.tensor).sum(dim=-1, keepdim=True)
        table = self.cayley_table
        metric = -table.permuted_signs[:, 0]
        metric[0] = 1.0
        return (self.tensor * other.tensor).mul_(metric).sum(dim=-1, keepdim=True)

    def matmul(self, other: Self | torch.Tensor) -> Self:
        a = self.tensor
        if isinstance(other, self.__class__):
            b = other.tensor
        else:
            b = (
                other
                if other.ndim <= self.target_dim or self.target_dim == other.ndim - 1
                else other.movedim(self.target_dim, -1)
            )

        squeeze_m = a.ndim == 2
        squeeze_n = b.ndim == 2
        if squeeze_m:
            a = a.unsqueeze(-3)
        if squeeze_n:
            b = b.unsqueeze(-2)
        if a.ndim < 3 or b.ndim < 3:
            raise ValueError(
                "matmul requires at least 1 non-hypercomplex matrix dimension",
            )

        m, k, d = a.shape[-3:]
        k2, n, d2 = b.shape[-3:]
        if k != k2 or d != d2:
            errstr = (
                f"Incompatible shapes for hypercomplex matmul: {a.shape} and {b.shape}"
            )
            raise ValueError(errstr)

        table = self._get_cayley_table(x=a, size=d)
        # Expand A into block left-multiplication matrix (..., M*D, K*D) and contract via 1 BLAS call
        l_a = a[..., table.indices] * table.left_signs
        l_a = l_a.movedim(-3, -2).reshape(*a.shape[:-3], m * d, k * d)
        b_flat = b.movedim(-2, -1).reshape(*b.shape[:-3], k * d, n)
        batch_shape = torch.broadcast_shapes(a.shape[:-3], b.shape[:-3])
        out = (l_a @ b_flat).reshape(*batch_shape, m, d, n).movedim(-2, -1)

        if squeeze_m:
            out = out.squeeze(-3)
        if squeeze_n:
            out = out.squeeze(-2)
        res = self.clone(out)
        if res.target_dim >= out.ndim:
            res.target_dim = out.ndim - 1
        return res

    def __matmul__(self, other: Self | torch.Tensor) -> Self:
        return self.matmul(other)

    def __invert__(self) -> Self:
        return self.clone(self.inverse())

    def __add__(self, other: torch.Tensor | Self | float) -> Self:
        if isinstance(other, self.__class__):
            other = other.tensor
        return self.clone(self.tensor + other)

    def __iadd__(self, other: torch.Tensor | Self | float) -> Self:
        if isinstance(other, self.__class__):
            other = other.tensor
        self.tensor += other
        return self

    def __sub__(self, other: torch.Tensor | Self | float) -> Self:
        if isinstance(other, self.__class__):
            other = other.tensor
        return self.clone(self.tensor - other)

    def __isub__(self, other: torch.Tensor | Self | float) -> Self:
        if isinstance(other, self.__class__):
            other = other.tensor
        self.tensor -= other
        return self

    def __truediv__(self, other: torch.Tensor | Self | complex) -> Self:
        if not isinstance(other, (torch.Tensor, self.__class__)):
            return self.clone(self.tensor / other)
        return self.clone(self.divide(None, other))

    def __itruediv__(self, other: torch.Tensor | Self | complex) -> Self:
        if not isinstance(other, (torch.Tensor, self.__class__)):
            self.tensor /= other
        else:
            self.tensor = self.divide(None, other)
        return self

    def __mul__(self, other: torch.Tensor | Self | float) -> Self:
        if not isinstance(other, (torch.Tensor, self.__class__)):
            return self.clone(self.tensor * other)
        return self.clone(self.multiply(None, other))

    def __imul__(self, other: torch.Tensor | Self | float) -> Self:
        if not isinstance(other, (torch.Tensor, self.__class__)):
            self.tensor *= other
        else:
            self.tensor = self.multiply(None, other)
        return self

    def __rmul__(self, other: float) -> Self:
        return self.__mul__(other)

    def __radd__(self, other: float) -> Self:
        return self.__add__(other)

    def __rsub__(self, other: float) -> Self:
        return -self + other

    def __rtruediv__(self, other: float) -> Self:
        return ~self * other

    def __rpow__(self, base: float | torch.Tensor) -> Self:
        log_base = base.log() if isinstance(base, torch.Tensor) else math.log(base)
        return self.clone(self.apply(self.tensor * log_base, op=torch.exp))

    def __pow__(self, other: torch.Tensor | Self | float) -> Self:
        return self.clone(self._hyper_pow(None, other))

    def __ipow__(self, other: torch.Tensor | Self | float) -> Self:
        self.tensor = self._hyper_pow(None, other)
        return self

    def __neg__(self) -> Self:
        return self.clone(-self.tensor)
