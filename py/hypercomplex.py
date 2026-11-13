from __future__ import annotations

from abc import ABCMeta, abstractmethod
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple, Self

import torch

from .utils import get_eps, strip_components

if TYPE_CHECKING:
    from collections.abc import Callable


class Hypercomplex(metaclass=ABCMeta):
    split_sign: bool

    @abstractmethod
    def to_vector(self, *_args: Any, **_kwargs: Any) -> Self: ...

    @property
    @abstractmethod
    def vector_tensor(self) -> torch.Tensor: ...

    @abstractmethod
    def angle(self) -> torch.Tensor: ...

    @abstractmethod
    def norm(self) -> torch.Tensor: ...

    @abstractmethod
    def norm_squared(self) -> torch.Tensor: ...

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
    def __rmul__(self, other: float) -> Self: ...

    @abstractmethod
    def __neg__(self) -> Self: ...

    @abstractmethod
    def __invert__(self) -> Self: ...


class CayleyTable(NamedTuple):
    permuted_signs: torch.Tensor
    indices: torch.Tensor

    @classmethod
    def build(
        cls,
        dim: int,
        *,
        split_sign: bool = False,
        dtype: torch.dtype = torch.float32,
        indice_dtype: torch.dtype = torch.int32,
        device: str | torch.device = "cpu",
    ) -> Self:
        signs = cls.build_signs(
            dim=dim,
            split_sign=split_sign,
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
        permuted_signs = signs[i_indices, indices]
        return cls(permuted_signs=permuted_signs, indices=indices)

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
        )

    @staticmethod
    def build_signs(
        dim: int,
        *,
        split_sign: bool = False,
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
            add_left = split_sign and h >= 2
            a1, a2 = a[..., :h], a[..., h:]
            b1, b2 = b[..., :h], b[..., h:]
            c_b2 = torch.cat([b2[..., :1], -b2[..., 1:]], dim=-1)
            c_b1 = torch.cat([b1[..., :1], -b1[..., 1:]], dim=-1)

            left = _rec_mul(a1, b1)
            left = (left.add_ if add_left else left.sub_)(_rec_mul(c_b2, a2))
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


_CAYLEY_TABLES: dict[tuple[int, bool], CayleyTable] = {}


def get_cayley_table(
    dim: int,
    *,
    split_sign: bool = False,
    build_dtype: torch.dtype = torch.float32,
    build_device: str | torch.device = "cpu",
) -> CayleyTable:
    key = (dim, split_sign)
    table = _CAYLEY_TABLES.get(key)
    if table is not None:
        return table
    table = CayleyTable.build(
        dim=dim,
        split_sign=split_sign,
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
        split_sign: bool = False,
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
        self.split_sign = split_sign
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
            split_sign=self.split_sign,
        )

    @property
    def size(self) -> int:
        return self.tensor.shape[-1]

    @property
    def vector_tensor(self) -> torch.Tensor:
        return self.tensor

    @property
    def is_embedded(self) -> bool:
        return self.size != self.original_size

    def embed(
        self,
        *,
        # Used if real_anchor is a tensor. Moves the anchor dimension if set.
        target_dim: int | None = None,
        # If it's a tensor, must broadcast to size 1 in the number dimension.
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
        obj.split_sign = self.split_sign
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

    @staticmethod
    def _cat(*args: torch.Tensor) -> torch.Tensor:
        return torch.cat(args, dim=-1)

    def conj(self, x: torch.Tensor | None = None) -> torch.Tensor:
        x = self._get_tensor(x)
        size = x.shape[-1]
        if size == 1:
            return x
        result = x.neg()
        result[..., 0] = x[..., 0]
        return result

    def norm_squared(self, x: torch.Tensor | None = None) -> torch.Tensor:
        x = self._get_tensor(x) ** 2
        return x.sum(dim=-1, keepdim=True).clamp_min_(self.eps)

    def norm(self, x: torch.Tensor | None = None) -> torch.Tensor:
        return self.norm_squared(x).sqrt_()

    def inverse(self, x: torch.Tensor | None = None):
        x = self._get_tensor(x)
        norm_squared = self.norm_squared(x)
        result = self.conj(x)
        return result.div_(norm_squared) if result is not x else result / norm_squared

    def multiply(self, x: torch.Tensor | None, y: torch.Tensor | Self) -> torch.Tensor:
        x = self._get_tensor(x)
        y = self._get_tensor(y)
        xsize, ysize = x.shape[-1], y.shape[-1]

        if xsize == 1 or ysize == 1:
            return x * y

        table = get_cayley_table(
            dim=xsize,
            split_sign=self.split_sign,
        ).to(device=x.device, dtype=x.dtype)
        m_y = y[..., table.indices].mul_(table.permuted_signs)
        return (x.unsqueeze(-2) @ m_y).squeeze(-2)

    def divide(
        self,
        x: torch.Tensor | Self | None,
        y: torch.Tensor | Self,
    ) -> torch.Tensor:
        return self.multiply(x, self.inverse(self._get_tensor(y)))

    def hyper_decompose(
        self,
        x: torch.Tensor | Self | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self._get_tensor(x)
        real, imag = x[..., :1], x[..., 1:]

        raw_imag_norm = torch.linalg.norm(imag, dim=-1, keepdim=True)

        # Detect vanishing imaginary part (pure real number)
        is_zero_imag = raw_imag_norm < (self.eps * 10.0)

        # Deterministic fallback direction: first imaginary axis e_1 = [1, 0, 0, ...]
        # In any Cayley-Dickson algebra, e_1^2 == -1 identically!
        fallback_dir = torch.zeros_like(imag)
        fallback_dir[..., :1] = 1.0

        # If imag is zero and real < 0 (i.e. number is -1.0),
        # use fallback_dir so angle pi has an imaginary axis to rotate through!
        use_fallback = real < 0
        use_fallback &= is_zero_imag

        normal_dir = imag / raw_imag_norm.masked_fill(is_zero_imag, self.eps)
        imag_dir = torch.where(use_fallback, fallback_dir, normal_dir)

        return real, raw_imag_norm, imag_dir

    def mean(self, dim: tuple[int, ...] | int | None = None) -> torch.Tensor:
        if dim is None:
            ndim = self.tensor.ndim
            dim = 0 if ndim < 3 else tuple(range(1, ndim - 1))
        return self.tensor.mean(dim=dim, keepdim=True)

    def var(self, dim: tuple[int, ...] | int | None = None) -> torch.Tensor:
        if dim is None:
            ndim = self.tensor.ndim
            dim = 0 if ndim < 3 else tuple(range(1, ndim - 1))
        diff = self.tensor - self.mean(dim=dim)
        energy = diff.square_().sum(dim=-1, keepdim=True)
        return energy.mean(dim=dim, keepdim=True)

    def std(self, dim: tuple[int, ...] | int | None = None) -> torch.Tensor:
        return self.var(dim=dim).sqrt_()

    # For example, prefer using hyper_apply to apply unary operations.
    def hyper_exp(self, x: torch.Tensor | Self | None = None) -> torch.Tensor:
        real, imag_norm, imag_dir = self.hyper_decompose(x)
        exp_real = real.exp()
        out_real = exp_real * imag_norm.cos()
        out_imag = imag_dir.mul_(imag_norm.sin_()).mul_(exp_real)
        return self._cat(out_real, out_imag)

    def hyper_sin(self, x: torch.Tensor | Self | None = None) -> torch.Tensor:
        real, imag_norm, imag_dir = self.hyper_decompose(x)
        out_real = real.sin().mul_(imag_norm.cosh())
        out_imag = imag_dir.mul_(real.cos().mul_(imag_norm.sinh_()))
        return self._cat(out_real, out_imag)

    def angle(self) -> torch.Tensor:
        real, imag_norm = self.hyper_decompose()[:2]
        return torch.atan2(imag_norm, real)

    def with_angle(self, new_angle: torch.Tensor) -> Self:
        imag_dir = self.hyper_decompose()[-1]
        new_real = new_angle.cos()
        new_imag = imag_dir * new_angle.sin()
        new_tensor = torch.cat((new_real, new_imag), dim=-1)
        return self.promote(new_tensor, move_dim=False)

    def to_vector(self, *_args: Any) -> Self:
        return self

    def hyper_apply(
        self,
        x: torch.Tensor | Self | None = None,
        *args: Any,
        # Needs to support complex tensors.
        op: Callable[..., torch.Tensor],
        # Use op_ to pass a keyword argument called op.
        **kwargs: Any,
    ) -> torch.Tensor:
        if "op_" in kwargs:
            kwargs["op"] = kwargs.pop("op_")
        x = self._get_tensor(x)
        real, imag_norm, imag_dir = self.hyper_decompose(x)
        w = op(torch.complex(real, imag_norm), *args, **kwargs)
        return self._cat(w.real, imag_dir.mul_(w.imag))

    def hyper_pow(
        self,
        x: torch.Tensor | Self | None,
        y: torch.Tensor | Self | float,
    ) -> torch.Tensor:
        if isinstance(y, (float, int)):
            return self.hyper_apply(x, y, op=torch.pow)
        ln_x = self.hyper_apply(x, op=torch.log)
        prod = self.multiply(ln_x, y)
        return self.hyper_apply(prod, op=torch.exp)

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

    def __pow__(self, other: torch.Tensor | Self | float) -> Self:
        return self.clone(self.hyper_pow(None, other))

    def __ipow__(self, other: torch.Tensor | Self | float) -> Self:
        self.tensor = self.hyper_pow(None, other)
        return self

    def __neg__(self) -> Self:
        return self.clone(-self.tensor)


class CliffordVector(NamedTuple):
    vector: torch.Tensor
    eps: float = 1e-06
    split_sign: bool = False

    @property
    def is_rotor(self) -> bool:
        return False

    @property
    def shape(self) -> torch.Size:
        return self.vector.shape

    @property
    def ndim(self) -> torch.Size:
        return self.vector.ndim

    def clone(self) -> Self:
        return self._replace(vector=self.vector.clone())

    def to(self, *args: Any, **kwargs: Any) -> Self:
        return self._replace(vector=self.vector.to(*args, **kwargs))

    def norm_squared(self) -> torch.Tensor:
        norm = (self.vector**2).sum(dim=-1, keepdim=True)
        return norm.clamp_min_(self.eps)

    def reverse(self) -> Self:
        return self

    def __invert__(self) -> Self:
        n2 = self.norm_squared()
        return self._replace(vector=self.vector / n2)

    def __add__(self, other: Self | torch.Tensor | float) -> Self:
        if isinstance(other, self.__class__):
            other = other.vector
        return self._replace(vector=self.vector + other)

    def __sub__(self, other: Self | torch.Tensor | float) -> Self:
        if isinstance(other, self.__class__):
            other = other.vector
        return self._replace(vector=self.vector - other)

    def _multiply_vvr(self, other: CliffordVector) -> CliffordRotor:
        a, b = self.vector, other.vector

        norm_a = torch.linalg.norm(a, dim=-1, keepdim=True).clamp_min_(self.eps)
        u = a / norm_a

        v_perp = strip_components(b, u, return_sums=False, dim=-1)
        norm_v = torch.linalg.norm(v_perp, dim=-1, keepdim=True)

        # --- ANTIPODAL SAFETY GUARD ---
        # If a and b are collinear (norm_v ~ 0):
        is_collinear = norm_v < (self.eps * 10.0)
        if is_collinear.any():
            # Deterministic fallback guaranteed never to vanish:
            min_idx = u.abs().argmin(dim=-1, keepdim=True)
            e_k = torch.zeros_like(u).scatter_(-1, min_idx, 1.0)
            v_ortho = e_k - (e_k * u).sum(dim=-1, keepdim=True) * u
            v_ortho_norm = torch.linalg.norm(
                v_ortho,
                dim=-1,
                keepdim=True,
            ).clamp_min_(self.eps)

            # If parallel, v_perp stays 0; if antiparallel, v_perp adopts the fallback plane!
            v = torch.where(
                is_collinear,
                v_ortho.div_(v_ortho_norm),
                v_perp.div_(norm_v.clamp_min(self.eps)),
            )
        else:
            v = v_perp.div_(norm_v.clamp_min_(self.eps))
        # ------------------------------

        scalar = (a * b).sum(dim=-1, keepdim=True)
        bivector_val = norm_a * norm_v

        return CliffordRotor(
            scalar=scalar,
            bivector_val=bivector_val,
            blade_u=u,
            blade_v=v,
            eps=self.eps,
            split_sign=self.split_sign,
        )

    def _multiply_vrv(self, other: CliffordRotor) -> Self:
        # VECTOR * ROTOR -> VECTOR
        a = self.vector
        s = other.scalar
        beta = other.bivector_val
        u, v = other.blade_u, other.blade_v

        if u is None or v is None:
            return self._replace(vector=a * s)

        # Magnitude of the rotor: r = sqrt(s^2 + beta^2)
        r2 = (
            (s.square().sub_(beta.square()))
            if self.split_sign
            else (s.square().add_(beta.square()))
        )
        r = r2.abs().sqrt().clamp_min(self.eps)

        a_perp, (a_u, a_v) = strip_components(a, u, v, return_sums=True, dim=-1)
        rot_u = s * a_u
        rot_u = (rot_u.add_ if self.split_sign else rot_u.sub_)(beta * a_v)
        rot_v = (s * a_v).add_(beta * a_u)

        # a_perp is scaled by the rotor's magnitude r so the entire vector scales uniformly!
        vec_out = (u * rot_u).add_(v * rot_v).add_(a_perp * r)
        return self._replace(vector=vec_out)

    def __mul__(self, other: CliffordStorage | torch.Tensor | float) -> CliffordStorage:
        if isinstance(other, CliffordVector):
            return self._multiply_vvr(other)
        if isinstance(other, CliffordRotor):
            return self._multiply_vrv(other)
        return self._replace(vector=self.vector * other)

    def __neg__(self) -> Self:
        return self._replace(vector=-self.vector)

    def __pow__(self, t: float | torch.Tensor) -> Self:
        norm_v = torch.linalg.norm(
            self.vector,
            dim=-1,
            keepdim=True,
        ).clamp_min_(self.eps)
        return self._replace(vector=self.vector * (norm_v.pow(t).div_(norm_v)))

    def apply_elementwise(
        self,
        op: Callable[..., torch.Tensor],
        *args: Any,
        **kwargs: Any,
    ) -> Self:
        return self._replace(vector=op(self.vector, *args, **kwargs))

    def apply_polar(
        self,
        op: Callable[..., torch.Tensor],
        *args: Any,
        **kwargs: Any,
    ) -> Self:
        norm_v = torch.linalg.norm(
            self.vector,
            dim=-1,
            keepdim=True,
        ).clamp_min_(self.eps)
        u = self.vector / norm_v
        return self._replace(vector=u.mul_(op(norm_v, *args, **kwargs)))

    def angle(self) -> torch.Tensor:
        raise NotImplementedError(
            "Angle is only defined for Rotors / relative differences.",
        )


    def centered(
        self,
        *,
        strength: float = 1.0,
        dim: tuple[int, ...] | int | None = None,
    ) -> Self:
        # Centers the representation across batch/spatial dimensions.
        # Shifts the spatial mean vector toward zero.
        if strength == 0.0:
            return self

        if dim is None:
            dim = tuple(range(1 if self.ndim > 2 else 0, self.ndim - 1))

        mean_vec = self.vector.mean(dim=dim, keepdim=True)
        if strength != 1:
            mean_vec *= strength
        return self._replace(vector=self.vector - mean_vec)

    def normalize_std(
        self,
        *,
        strength: float = 1.0,
        dim: tuple[int, ...] | int | None = None,
    ) -> Self:
        # Normalizes the variance/spread across batch/spatial dimensions.
        # Scales angular standard deviation around the circular mean.
        if strength == 0.0:
            return self
        if dim is None:
            dim = tuple(range(1 if self.ndim > 2 else 0, self.ndim - 1))

        # Energy variance: E[||v - mean||^2]
        mean_vec = self.vector.mean(dim=dim, keepdim=True)
        diff = self.vector - mean_vec
        var = diff.square().sum(dim=-1, keepdim=True).mean(dim=dim, keepdim=True)
        std = var.sqrt_().clamp_min_(self.eps)

        # Continuous Lie scaling: std^(-strength)
        scale = std.pow_(-strength)
        new_vector = diff.mul_(scale).add_(mean_vec)
        return self._replace(vector=new_vector)


class CliffordRotor(NamedTuple):
    scalar: torch.Tensor
    bivector_val: torch.Tensor
    eps: float = 1e-06
    split_sign: bool = False
    blade_u: torch.Tensor | None = None
    blade_v: torch.Tensor | None = None

    @property
    def is_rotor(self) -> bool:
        return True

    @property
    def shape(self) -> torch.Size:
        return self.scalar.shape

    @property
    def ndim(self) -> torch.Size:
        return self.scalar.ndim

    def clone(self) -> Self:
        return self.__class__(
            *(val.clone() if isinstance(val, torch.Tensor) else val for val in self)
        )

    def to(self, *args: Any, **kwargs: Any) -> Self:
        return self.__class__(
            *(
                val.to(*args, **kwargs) if isinstance(val, torch.Tensor) else val
                for val in self
            ),
        )

    def norm_squared(
        self,
    ) -> torch.Tensor:
        total, bv_squared = self.scalar**2, self.bivector_val**2
        total = (
            total.add_(bv_squared)
            if not self.split_sign
            else total.sub_(bv_squared).abs_()
        )
        return total.clamp_min_(self.eps)

    def reverse(self) -> Self:
        return self._replace(bivector_val=self.bivector_val.neg())

    def __invert__(self) -> Self:
        n2 = self.norm_squared()
        new_scalar = self.scalar / n2
        new_bv = self.bivector_val / n2.neg_()
        return self._replace(scalar=new_scalar, bivector_val=new_bv)

    def __add__(self, other: Self | torch.Tensor | float) -> Self:
        oscalar, obv = (
            (other.scalar, other.bivector_val)
            if isinstance(other, self.__class__)
            else (other, None)
        )
        return self._replace(
            scalar=self.scalar + oscalar,
            bivector_val=self.bivector_val if obv is None else self.bivector_val + obv,
        )

    def __sub__(self, other: Self | torch.Tensor | float) -> Self:
        oscalar, obv = (
            (other.scalar, other.bivector_val)
            if isinstance(other, self.__class__)
            else (other, None)
        )
        return self._replace(
            scalar=self.scalar - oscalar,
            bivector_val=self.bivector_val if obv is None else self.bivector_val - obv,
        )

    def _multiply_rvv(self, other: CliffordVector) -> CliffordVector:
        # ROTOR * VECTOR -> VECTOR
        b = other.vector
        s = self.scalar
        beta = self.bivector_val
        u, v = self.blade_u, self.blade_v

        builder = partial(CliffordVector, eps=self.eps, split_sign=self.split_sign)
        if u is None or v is None:
            return builder(vector=b * s)

        r2 = (
            beta.square().sub_(s.square())
            if self.split_sign
            else beta.square().add_(s.square())
        )
        r = r2.abs().sqrt_().clamp_min_(self.eps)

        b_perp, (b_u, b_v) = strip_components(b, u, v, return_sums=True, dim=-1)
        rot_u = s * b_u + beta * b_v
        rot_v = s * b_v
        rot_v = (rot_v.add_ if self.split_sign else rot_v.sub_)(beta * b_u)

        vec_out = (u * rot_u).add_(v * rot_v).add_(b_perp * r)
        return builder(vector=vec_out)

    def _multiply_rrr(self, other: Self) -> Self:
        # ROTOR * ROTOR -> ROTOR
        s1, b1 = self.scalar, self.bivector_val
        s2, b2 = other.scalar, other.bivector_val
        u1, v1 = self.blade_u, self.blade_v
        u2, v2 = other.blade_u, other.blade_v

        # 1. Trivial dilation fallback if blades are missing
        if not all(val is not None for val in (u1, v1, u2, v2)):
            new_bv_val = s1 * b2 if u1 is None or v1 is None else b1 * s2
            return self._replace(
                scalar=s1 * s2,
                bivector_val=new_bv_val,
                blade_u=u2 if u1 is None else u1,
                blade_v=v2 if v1 is None else v1,
            )

        # 2. Check plane alignment: det = <u1 ^ v1, u2 ^ v2>
        dot_u1_u2 = (u1 * u2).sum(dim=-1, keepdim=True)
        dot_v1_v2 = (v1 * v2).sum(dim=-1, keepdim=True)
        dot_u1_v2 = (u1 * v2).sum(dim=-1, keepdim=True)
        dot_v1_u2 = (v1 * u2).sum(dim=-1, keepdim=True)
        plane_det = (dot_u1_u2 * dot_v1_v2).sub_(dot_u1_v2 * dot_v1_u2)

        is_coplanar = plane_det.abs() > 0.999

        # Coplanar 2D Complex Product
        coplanar_s = s1 * s2
        coplanar_s = (coplanar_s.add_ if self.split_sign else coplanar_s.sub_)(b1 * b2)
        coplanar_b = (s1 * b2).add_(b1 * s2)

        if is_coplanar.all():
            return self._replace(
                scalar=coplanar_s,
                bivector_val=coplanar_b.mul_(plane_det.sign()),
                blade_u=u1,
                blade_v=v1,
            )

        # 3. Non-coplanar composition:
        # Instead of tracking only u2, rotate the ENTIRE frame (u2, v2) through R1!
        # Both calls use _multiply_vrv (Vector * Rotor -> Vector), which is exact.
        vbuilder = partial(CliffordVector, eps=self.eps, split_sign=self.split_sign)
        u2_rot = (vbuilder(u2) * self).vector
        v2_rot = (vbuilder(v2) * self).vector

        # The net rotation plane is the dominant 2-blade of the transformed frame:
        # Gram-Schmidt on (u2_rot, v2_rot) yields the exact rotated plane!
        net_u = u2_rot / torch.linalg.norm(
            u2_rot,
            dim=-1,
            keepdim=True,
        ).clamp_min_(self.eps)
        v_perp = strip_components(v2_rot, net_u, dim=-1)
        net_v = v_perp / torch.linalg.norm(
            v_perp,
            dim=-1,
            keepdim=True,
        ).clamp_min_(self.eps)

        r1 = (s1**2).add_(b1**2).sqrt_()
        r2 = (s2**2).add_(b2**2).sqrt_()
        net_scale = r1.mul_(r2)

        # Angle from trace of the 2D projected rotation:
        trace = (
            (u2 * u2_rot)
            .sum(dim=-1, keepdim=True)
            .add_((v2 * v2_rot).sum(dim=-1, keepdim=True))
        )
        skew = (
            (u2 * v2_rot)
            .sum(dim=-1, keepdim=True)
            .sub_((v2 * u2_rot).sum(dim=-1, keepdim=True))
        )
        net_theta = torch.atan2(skew, trace)

        non_coplanar_s = net_scale * net_theta.cos()
        non_coplanar_b = net_scale * net_theta.sin_()

        final_s = torch.where(is_coplanar, coplanar_s, non_coplanar_s)
        final_b = torch.where(
            is_coplanar,
            coplanar_b.mul_(plane_det.sign()),
            non_coplanar_b,
        )
        final_u = torch.where(is_coplanar, u1, net_u)
        final_v = torch.where(is_coplanar, v1, net_v)

        return self._replace(
            scalar=final_s,
            bivector_val=final_b,
            blade_u=final_u,
            blade_v=final_v,
        )

    def __mul__(self, other: CliffordStorage | torch.Tensor | float) -> CliffordStorage:
        if isinstance(other, CliffordVector):
            return self._multiply_rvv(other)
        if isinstance(other, CliffordRotor):
            return self._multiply_rrr(other)
        return self._replace(
            scalar=self.scalar * other,
            bivector_val=self.bivector_val * other,
        )

    def __neg__(self) -> Self:
        return self._replace(scalar=-self.scalar, bivector_val=-self.bivector_val)

    def __pow__(self, t: float | torch.Tensor) -> Self:
        s = self.scalar
        beta = self.bivector_val

        # Use atan2 for the angle in all modes to guarantee NO NaNs!
        theta = torch.atan2(beta, s)
        new_theta = theta * t

        # Base magnitude
        r = (s**2).add_(beta**2).sqrt_().clamp_min_(self.eps)
        new_r = r.pow(t) if not isinstance(t, (int, float)) or t != 1.0 else r

        if self.split_sign:
            # Hyperbolic boost (split-complex)
            new_scalar = new_theta.cosh().mul_(new_r)
            new_bv_val = new_theta.sinh_().mul_(new_r)
        else:
            # Spherical rotation (Euclidean)
            new_scalar = new_theta.cos().mul_(new_r)
            new_bv_val = new_theta.sin_().mul_(new_r)
        return self._replace(scalar=new_scalar, bivector_val=new_bv_val)

    def apply(self, op: Callable[..., torch.Tensor], *args: Any, **kwargs: Any) -> Self:
        z = torch.complex(self.scalar, self.bivector_val)
        w = op(z, *args, **kwargs)
        return self._replace(scalar=w.real, bivector_val=w.imag)

    def angle(self) -> torch.Tensor:
        return torch.atan2(self.bivector_val, self.scalar)

    def centered(
        self,
        *,
        strength: float = 1.0,
        dim: tuple[int, ...] | int | None = None,
    ) -> Self:
        # Centers the representation across batch/spatial dimensions.
        # Shifts the circular mean rotation angle toward zero.
        if strength == 0.0:
            return self

        if dim is None:
            dim = tuple(range(1 if self.ndim > 2 else 0, self.ndim - 1))

        # Rotor centering: circular angle shift
        theta = self.angle()
        # Circular mean angle using average phasor
        mean_s = self.scalar.mean(dim=dim, keepdim=True)
        mean_b = self.bivector_val.mean(dim=dim, keepdim=True)
        mean_theta = torch.atan2(mean_b, mean_s)
        if strength != 1:
            mean_theta *= strength
        new_theta = theta.sub_(mean_theta)

        # Preserve magnitude r while updating angle
        r = (
            self.bivector_val.square()
            .add_(self.scalar.square())
            .sqrt_()
            .clamp_min_(self.eps)
        )
        new_scalar = r * (new_theta.cosh() if self.split_sign else new_theta.cos())
        new_bv_val = r * (new_theta.sinh() if self.split_sign else new_theta.sin())
        return self._replace(scalar=new_scalar, bivector_val=new_bv_val)

    def normalize_std(
        self,
        *,
        strength: float = 1.0,
        dim: tuple[int, ...] | int | None = None,
    ) -> Self:
        # Normalizes the variance/spread across batch/spatial dimensions.
        # Scales angular standard deviation around the circular mean.
        if strength == 0.0:
            return self
        if dim is None:
            dim = tuple(range(1 if self.ndim > 2 else 0, self.ndim - 1))

        # Rotor std normalization: scale angular deviation
        theta = self.angle()
        mean_s = self.scalar.mean(dim=dim, keepdim=True)
        mean_b = self.bivector_val.mean(dim=dim, keepdim=True)
        mean_theta = torch.atan2(mean_b, mean_s)

        # Angular deviation wrapped to [-pi, pi]
        # delta_theta = (theta - mean_theta + torch.pi) % (2.0 * torch.pi) - torch.pi
        delta_theta = theta.sub_(mean_theta).add_(torch.pi)
        delta_theta %= 2.0 * torch.pi
        delta_theta -= torch.pi
        ang_var = delta_theta.square().mean(dim=dim, keepdim=True)
        ang_std = ang_var.sqrt_().clamp_min_(self.eps)

        scale = ang_std.pow_(-strength)
        new_theta = mean_theta.add_(delta_theta.mul_(scale))

        r = (
            self.bivector_val.square()
            .add_(self.scalar.square())
            .sqrt_()
            .clamp_min_(self.eps)
        )
        new_scalar = r * (new_theta.cosh() if self.split_sign else new_theta.cos())
        new_bv_val = r * (new_theta.sinh() if self.split_sign else new_theta.sin())
        return self._replace(scalar=new_scalar, bivector_val=new_bv_val)


CliffordStorage = CliffordVector | CliffordRotor


class CliffordHypercomplex(Hypercomplex):
    #     Clifford / Geometric Algebra Cl(D, 0) element for tensor dimensions.
    #
    #     Represents a multivector in a reduced, factorized O(D) representation:
    #         X = scalar + vector + bivector_magnitude * (blade_u ^ blade_v)
    #
    #     - Grade 0: scalar (shape [..., 1])
    #     - Grade 1: vector (shape [..., D])
    #     - Grade 2: simple bivector / 2-blade stored as orthonormal pair (u, v)
    #                and magnitude beta (shape [..., 1]).

    storage: CliffordStorage

    def __init__(
        self,
        tensor: torch.Tensor,
        *,
        target_dim: int = -1,
        move_dim: bool = True,
        split_sign: bool = False,
        eps: float | None = None,
    ):
        if target_dim < 0:
            target_dim = tensor.ndim + target_dim
        if eps is None:
            eps = get_eps(eps=eps, ref=tensor)
        self.eps = eps
        self.target_dim = target_dim
        v = (
            tensor
            if target_dim == tensor.ndim - 1 or not move_dim
            else tensor.movedim(target_dim, -1)
        )
        self.storage = CliffordVector(v, eps=self.eps, split_sign=split_sign)

    @property
    def is_rotor(self) -> bool:
        return self.storage.is_rotor

    @property
    def split_sign(self) -> bool:
        return self.storage.split_sign

    @split_sign.setter
    def split_sign(self, value: bool) -> None:
        self.storage = self.storage._replace(split_sign=value)

    def promote(self, tensor: torch.Tensor, *, move_dim: bool = True) -> Self:
        if self.is_rotor:
            raise ValueError("Can't promote from a rotor")
        tshp, shp = tensor.shape, self.storage.shape
        td = self.target_dim
        if (
            tensor.ndim != self.vector_tensor.ndim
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
            split_sign=self.split_sign,
        )

    @classmethod
    def _build(
        cls,
        *,
        split_sign: bool,
        target_dim: int,
        eps: float,
        storage: CliffordStorage | None = None,
        scalar: torch.Tensor | None = None,
        vector: torch.Tensor | None = None,
        bivector_val: torch.Tensor | None = None,
        blade_u: torch.Tensor | None = None,
        blade_v: torch.Tensor | None = None,
        is_rotor: bool | None = None,
    ) -> Self:
        obj = cls.__new__(cls)
        obj.target_dim = target_dim
        obj.eps = eps
        if storage is not None:
            obj.storage = storage
            return obj
        if not is_rotor:
            if vector is None:
                raise ValueError("vector must be set when building a vector")
            obj.storage = CliffordVector(vector, eps=eps, split_sign=split_sign)
            return obj
        if scalar is None or bivector_val is None:
            raise ValueError(
                "scalar and bivector_val must be set when building a rotor",
            )
        obj.storage = CliffordRotor(
            scalar=scalar,
            bivector_val=bivector_val,
            blade_u=blade_u,
            blade_v=blade_v,
            eps=eps,
            split_sign=split_sign,
        )
        return obj

    def _build_from_ref(
        self,
        *,
        storage: CliffordStorage | None = None,
        scalar: torch.Tensor | None = None,
        vector: torch.Tensor | None = None,
        bivector_val: torch.Tensor | None = None,
        is_rotor: bool | None = None,
        blade_u: torch.Tensor | None = None,
        blade_v: torch.Tensor | None = None,
    ) -> Self:
        builder = partial(
            self._build,
            eps=self.eps,
            target_dim=self.target_dim,
            split_sign=self.split_sign,
        )
        if storage is not None:
            return builder(storage=storage)
        i_am_rotor = self.is_rotor
        building_rotor = i_am_rotor if is_rotor is None else is_rotor
        st: CliffordStorage = self.storage
        match st:
            case CliffordRotor() if building_rotor:
                scalar = st.scalar if scalar is None else scalar
                bivector_val = st.bivector_val if bivector_val is None else bivector_val
            case CliffordVector() if not building_rotor and vector is None:
                vector = st.vector
        return builder(
            scalar=scalar,
            vector=vector,
            bivector_val=bivector_val,
            is_rotor=building_rotor,
            blade_u=blade_u,
            blade_v=blade_v,
        )

    def _from_storage(self, storage: CliffordStorage) -> Self:
        return self._build_from_ref(storage=storage)

    @property
    def string_type(self):
        return "rotor" if self.is_rotor else "vector"

    @property
    def vector_tensor(self) -> torch.Tensor:
        st = self.storage
        if isinstance(st, CliffordVector):
            return st.vector
        raise RuntimeError("Can't get tensor (vector) for a rotor")

    def extract(self) -> torch.Tensor:
        # Extract the Grade-1 vector back to the original tensor dimension layout.
        st = self.storage
        if not isinstance(st, CliffordVector):
            raise RuntimeError("Can't extract a rotor")  # noqa: TRY004
        v = st.vector
        return v if self.target_dim == v.ndim - 1 else v.movedim(-1, self.target_dim)

    def clone(self) -> Self:
        return self._from_storage(self.storage.clone())

    def to(self, *args: Any, **kwargs: Any) -> Self:
        return self._from_storage(self.storage.to(*args, **kwargs))

    # -------------------------------------------------------------------------
    # Algebraic Norms and Inversion
    # -------------------------------------------------------------------------

    def norm_squared(self) -> torch.Tensor:
        # Calculates the squared magnitude: ||s||^2 + ||v||^2 + ||B||^2.
        return self.storage.norm_squared()

    def norm(self) -> torch.Tensor:
        return self.norm_squared().sqrt_()

    def reverse(self) -> Self:
        # Clifford Reversion (~X).
        # Reverses the order of vector factors:
        # - Scalars (Grade 0) are unchanged: ~s = s
        # - Vectors (Grade 1) are unchanged: ~v = v
        # - Bivectors (Grade 2) flip sign: ~(u ^ v) = (v ^ u) = -(u ^ v)
        return self._from_storage(self.storage.reverse())

    def inverse(self) -> Self:
        # Multiplicative inverse: X^-1 = ~X / ||X||^2.
        return self._from_storage(~self.storage)

    def __invert__(self) -> Self:
        return self.inverse()

    # -------------------------------------------------------------------------
    # Geometric Product & Arithmetic
    # -------------------------------------------------------------------------

    def get_scalar_value(self, other: Any) -> float | torch.Tensor | None:  # noqa: PLR0911
        if isinstance(other, (float, int)):
            return float(other)
        if not isinstance(other, torch.Tensor):
            return None
        st = self.storage
        ndim = st.ndim
        if other.ndim > ndim:
            errstr = f"Input tensor value with shape {other.shape} (ndim={other.ndim}) cannot be used for operations with self shape {self.storage.shape} (ndim={ndim})"
            raise ValueError(errstr)
        if other.ndim == 0 or other.numel() == 1:
            return other.reshape(())

        if other.shape[:-1] == st.shape[:-1] and other.shape[-1] == 1:
            return other

        if other.ndim > self.target_dim and other.shape[self.target_dim] == 1:
            if self.target_dim != other.ndim - 1:
                other = other.movedim(self.target_dim, -1)
        elif other.shape[-1] != 1:
            return None
        if other.ndim == ndim:
            return other
        return other.reshape((*other.shape, *(1,) * (ndim - other.ndim)))

    def _add_sub(
        self,
        other: torch.Tensor | Self | float,
        *,
        subtract: bool = False,
    ) -> Self:
        sval = self.get_scalar_value(other)
        if sval is not None:
            return self._from_storage(
                self.storage - sval if subtract else self.storage + sval,
            )
        opname = "subtract" if subtract else "add"
        if isinstance(other, torch.Tensor):
            if self.is_rotor:
                errstr = f"Cannot {opname} a vector with a rotor"
                raise TypeError(errstr)
            other = self.__class__(other, target_dim=self.target_dim, eps=self.eps)
        elif self.is_rotor != other.is_rotor:
            errstr = f"Cannot {opname} a {other.string_type} with a {self.string_type}."
            raise TypeError(errstr)

        new_storage = (
            self.storage - other.storage if subtract else self.storage + other.storage
        )
        return self._from_storage(new_storage)

    def __add__(self, other: torch.Tensor | Self | float) -> Self:
        return self._add_sub(other)

    def __sub__(self, other: torch.Tensor | Self | float) -> Self:
        return self._add_sub(other, subtract=True)

    def __neg__(self) -> Self:
        return self._from_storage(-self.storage)

    # Projects out orthonormal components from the base.
    def _strip_components(
        self,
        base: torch.Tensor,
        *args: torch.Tensor,
        return_sums: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        return strip_components(base, *args, return_sums=return_sums, dim=-1)

    def multiply(self, other: Self | torch.Tensor | float) -> Self:
        # The Clifford Geometric Product: a * b = a . b + a ^ b.
        sval = self.get_scalar_value(other)
        if sval is not None:
            other = sval
        elif isinstance(other, torch.Tensor):
            other = self.__class__(
                other,
                target_dim=self.target_dim,
                split_sign=self.split_sign,
                eps=self.eps,
            ).storage
        else:
            other = other.storage
        return self._from_storage(self.storage * other)

    def __mul__(self, other: Self | torch.Tensor | float) -> Self:
        return self.multiply(other)

    def __rmul__(self, other: float) -> Self:
        return self.multiply(other)

    def __truediv__(self, other: Self | torch.Tensor | float) -> Self:
        sval = self.get_scalar_value(other)
        if sval is not None:
            sval = sval.reciprocal() if isinstance(sval, torch.Tensor) else 1.0 / sval
            return self.multiply(sval)
        if isinstance(other, torch.Tensor):
            other = self.__class__(other, target_dim=self.target_dim, eps=self.eps)
        return self.multiply(other.inverse())

    # -------------------------------------------------------------------------
    # Rotor Exponentiation & Unary Operations
    # -------------------------------------------------------------------------

    def __pow__(self, t: float | torch.Tensor) -> Self:
        t = self.get_scalar_value(t)
        if t is None:
            raise ValueError(
                "Input to pow must be compatible with scalar treatment",
            )
        return self._from_storage(self.storage**t)

    def centered(
        self,
        *,
        strength: float = 1.0,
        dim: tuple[int, ...] | int | None = None,
    ) -> Self:
        """Centers the representation across batch/spatial dimensions.

        - For Vectors: Shifts the spatial mean vector toward zero.
        - For Rotors: Shifts the circular mean rotation angle toward zero.
        """
        return self._from_storage(self.storage.centered(strength=strength, dim=dim))

    def normalize_std(
        self,
        strength: float = 1.0,
        dim: tuple[int, ...] | int | None = None,
    ) -> Self:
        """Normalizes the variance/spread across batch/spatial dimensions.

        - For Vectors: Scales energy variance (trace of covariance) to 1.0.
        - For Rotors: Scales angular standard deviation around the circular mean.
        """
        return self._from_storage(
            self.storage.normalize_std(strength=strength, dim=dim),
        )

    def angle(self) -> torch.Tensor:
        # Returns the rotation angle theta in radians.
        return self.storage.angle()

    def with_angle(self, new_angle: torch.Tensor) -> Self:
        # Reconstructs the rotor with a new angle, preserving the rotation plane.
        st = self.storage
        if not isinstance(st, CliffordRotor):
            raise TypeError(
                "with_angle is only defined for Rotors / relative differences.",
            )

        new_scalar = new_angle.cosh() if self.split_sign else new_angle.cos()
        new_beta = new_angle.sinh() if self.split_sign else new_angle.sin()

        return self._from_storage(st._replace(scalar=new_scalar, bivector_val=new_beta))

    def to_vector(self, reference: Self | None = None) -> Self:
        # Converts a Rotor/Bivector twist into a physical Vector perturbation.
        # If already a Vector, returns self.
        if not isinstance(self.storage, CliffordRotor):
            return self
        st = self.storage
        # If it has a defined rotation plane, the twist vector points along blade_v
        if st.blade_v is not None:
            # Vector pointing 90 degrees away in the plane, scaled by bivector magnitude
            twist_vec = st.bivector_val * st.blade_v
        elif reference is not None and not reference.is_rotor:
            # Fallback: if no plane is set, scale along the reference vector
            twist_vec = st.scalar * reference.storage.vector
        else:
            raise ValueError("No reference to create a vector from")

        return self._build_from_ref(vector=twist_vec, is_rotor=False)

    def apply(
        self,
        op: Callable[..., torch.Tensor],
        *args: Any,
        elementwise: bool = False,
        **kwargs: Any,
    ) -> Self:
        st = self.storage
        # 1. ROTORS: Exact 2D complex subalgebra (scalar + i * bivector)
        if isinstance(st, CliffordRotor):
            st = st.apply(op, *args, **kwargs)
        else:
            st = (st.apply_elementwise if elementwise else st.apply_polar)(
                op,
                *args,
                **kwargs,
            )
        return self._from_storage(st)
