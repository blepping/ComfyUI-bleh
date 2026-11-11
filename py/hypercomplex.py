from __future__ import annotations

from abc import ABCMeta, abstractmethod
from typing import TYPE_CHECKING, Any, NamedTuple, Self

import torch

from .utils import get_eps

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
    def extract(self, **kwargs: Any) -> torch.Tensor: ...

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

    def extract(self, **_kwargs: Any) -> torch.Tensor:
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

    #
    #     def hyper_decompose(
    #         self,
    #         x: torch.Tensor | Self | None = None,
    #     ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    #         x = self._get_tensor(x)
    #         real, imag = x[..., :1], x[..., 1:]
    #         imag_norm = torch.linalg.norm(imag, dim=-1, keepdim=True).clamp_min_(self.eps)
    #         imag_dir = imag / imag_norm
    #         return real, imag_norm, imag_dir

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

    def __init__(
        self,
        tensor: torch.Tensor,
        *,
        target_dim: int = -1,
        move_dim: bool = True,
        split_sign: bool = False,
        eps: float | None = None,
    ):
        self.is_rotor = False
        self.split_sign = split_sign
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
        self.vector = v
        self.scalar = v.new_zeros((*v.shape[:-1], 1))
        self.bivector_val = torch.zeros_like(self.scalar)
        self.blade_u = None
        self.blade_v = None

    def promote(self, tensor: torch.Tensor, *, move_dim: bool = True) -> Self:
        if self.is_rotor:
            raise ValueError("Can't promote from a rotor")
        tshp, shp = tensor.shape, self.vector.shape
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
        scalar: torch.Tensor,
        vector: torch.Tensor,
        bivector_val: torch.Tensor,
        is_rotor: bool,
        split_sign: bool,
        target_dim: int,
        eps: float,
        blade_u: torch.Tensor | None = None,
        blade_v: torch.Tensor | None = None,
    ) -> Self:
        obj = cls.__new__(cls)
        obj.scalar = scalar
        obj.vector = vector
        obj.bivector_val = bivector_val
        obj.blade_u = blade_u
        obj.blade_v = blade_v
        obj.is_rotor = is_rotor
        obj.split_sign = split_sign
        obj.target_dim = target_dim
        obj.eps = eps
        return obj

    def _build_from_ref(
        self,
        *,
        scalar: torch.Tensor | None = None,
        vector: torch.Tensor | None = None,
        bivector_val: torch.Tensor | None = None,
        is_rotor: bool | None = None,
        blade_u: torch.Tensor | None = None,
        blade_v: torch.Tensor | None = None,
    ) -> Self:
        return self._build(
            scalar=torch.zeros_like(self.scalar) if scalar is None else scalar,
            vector=torch.zeros_like(self.vector) if vector is None else vector,
            bivector_val=torch.zeros_like(self.bivector_val)
            if bivector_val is None
            else bivector_val,
            is_rotor=self.is_rotor if is_rotor is None else is_rotor,
            eps=self.eps,
            target_dim=self.target_dim,
            split_sign=self.split_sign,
            blade_u=blade_u,
            blade_v=blade_v,
        )

    @property
    def string_type(self):
        return "rotor" if self.is_rotor else "vector"

    @property
    def dim(self) -> int:
        if self.vector is not None:
            return self.vector.shape[-1]
        if self.blade_u is not None:
            return self.blade_u.shape[-1]
        return 0

    @property
    def vector_tensor(self) -> torch.Tensor:
        if self.is_rotor:
            raise RuntimeError("Can't get tensor (vector) for a rotor")
        return self.vector

    def extract(self, *, fold_scalar: bool = True, **_kwargs: Any) -> torch.Tensor:
        # Extract the Grade-1 vector back to the original tensor dimension layout.
        if self.is_rotor:
            raise RuntimeError("Can't extract a rotor")
        v = self.vector
        if fold_scalar:
            v = v + self.scalar
        return v if self.target_dim == v.ndim - 1 else v.movedim(-1, self.target_dim)

    def clone(self) -> Self:
        return self._build_from_ref(
            scalar=self.scalar.clone(),
            vector=self.vector.clone(),
            bivector_val=self.bivector_val.clone(),
            blade_u=None if self.blade_u is None else self.blade_u.clone(),
            blade_v=None if self.blade_v is None else self.blade_v.clone(),
        )

    def to(self, *args: Any, **kwargs: Any) -> Self:
        return self._build_from_ref(
            scalar=self.scalar.to(*args, **kwargs),
            vector=self.vector.to(*args, **kwargs),
            bivector_val=self.bivector_val.to(*args, **kwargs),
            blade_u=None if self.blade_u is None else self.blade_u.to(*args, **kwargs),
            blade_v=None if self.blade_v is None else self.blade_v.to(*args, **kwargs),
        )

    # -------------------------------------------------------------------------
    # Algebraic Norms and Inversion
    # -------------------------------------------------------------------------

    def norm_squared(self) -> torch.Tensor:
        # Calculates the squared magnitude: ||s||^2 + ||v||^2 + ||B||^2.
        total = self.scalar.square()
        total += self.vector.square().sum(dim=-1, keepdim=True)
        if not (self.is_rotor and self.split_sign):
            return total.add_(self.bivector_val.square()).clamp_min_(self.eps)
        diff = total - self.bivector_val.square()
        return diff.abs().clamp_min_(self.eps).mul_(diff.sign_())

    def norm(self) -> torch.Tensor:
        result = self.norm_squared()
        return (result.abs_() if self.split_sign else result).sqrt_()

    def reverse(self) -> Self:
        # Clifford Reversion (~X).
        # Reverses the order of vector factors:
        # - Scalars (Grade 0) are unchanged: ~s = s
        # - Vectors (Grade 1) are unchanged: ~v = v
        # - Bivectors (Grade 2) flip sign: ~(u ^ v) = (v ^ u) = -(u ^ v)
        return self._build_from_ref(
            scalar=self.scalar.clone(),
            vector=self.vector.clone(),
            bivector_val=-self.bivector_val,
            blade_u=self.blade_u,
            blade_v=self.blade_v,
        )

    def inverse(self) -> Self:
        # Multiplicative inverse: X^-1 = ~X / ||X||^2.
        n2 = self.norm_squared()
        return self._build_from_ref(
            scalar=self.scalar / n2,
            vector=self.vector / n2,
            bivector_val=self.bivector_val.neg().div_(n2),
            blade_u=self.blade_u,
            blade_v=self.blade_v,
        )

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
        if other.ndim > self.vector.ndim:
            errstr = f"Input tensor value with shape {other.shape} (ndim={other.ndim}) cannot be used for operations with self shape {self.vector.shape} (ndim={self.vector.ndim})"
            raise ValueError(errstr)
        if other.ndim == 0 or other.numel() == 1:
            return other.reshape(())

        if other.shape[:-1] == self.vector.shape[:-1] and other.shape[-1] == 1:
            return other

        if other.ndim > self.target_dim and other.shape[self.target_dim] == 1:
            if self.target_dim != other.ndim - 1:
                other = other.movedim(self.target_dim, -1)
        elif other.shape[-1] != 1:
            return None
        if other.ndim == self.vector.ndim:
            return other
        return other.reshape((*other.shape, *(1,) * (self.vector.ndim - other.ndim)))

    def _add_sub(
        self,
        other: torch.Tensor | Self | float,
        *,
        subtract: bool = False,
    ) -> Self:
        sval = self.get_scalar_value(other)
        if sval is not None:
            return self._build_from_ref(
                scalar=self.scalar - sval if subtract else self.scalar + sval,
                vector=self.vector.clone(),
                bivector_val=self.bivector_val.clone(),
                blade_u=self.blade_u,
                blade_v=self.blade_v,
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

        if subtract:
            new_scalar = self.scalar - other.scalar
            new_vector = self.vector - other.vector
            new_bv_val = self.bivector_val - other.bivector_val
        else:
            new_scalar = self.scalar + other.scalar
            new_vector = self.vector + other.vector
            new_bv_val = self.bivector_val + other.bivector_val
        return self._build_from_ref(
            scalar=new_scalar,
            vector=new_vector,
            bivector_val=new_bv_val,
            blade_u=self.blade_u if self.blade_u is not None else other.blade_u,
            blade_v=self.blade_v if self.blade_v is not None else other.blade_v,
        )

    def __add__(self, other: torch.Tensor | Self | float) -> Self:
        return self._add_sub(other)

    def __sub__(self, other: torch.Tensor | Self | float) -> Self:
        return self._add_sub(other, subtract=True)

    def __neg__(self) -> Self:
        return self._build_from_ref(
            scalar=-self.scalar,
            vector=-self.vector,
            bivector_val=-self.bivector_val,
            blade_u=self.blade_u,
            blade_v=self.blade_v,
        )

    # Projects out orthonormal components from the base.
    def _strip_components(
        self,
        base: torch.Tensor,
        *args: torch.Tensor,
        return_sums: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        sums = []
        perp = None
        for component in args:
            dot = (base * component).sum(dim=-1, keepdim=True)
            if return_sums:
                sums.append(dot)
            if perp is None:
                perp = component * (dot.neg() if return_sums else dot.neg_())
            else:
                perp -= component * dot
        perp = perp.add_(base) if perp is not None else base
        return (perp, sums) if return_sums else perp

    def _multiply_vvr(self, other: Self) -> Self:
        a, b = self.vector, other.vector

        norm_a = torch.linalg.norm(a, dim=-1, keepdim=True).clamp_min_(self.eps)
        u = a / norm_a

        v_perp = self._strip_components(b, u, return_sums=False)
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

        return self._build_from_ref(
            scalar=scalar,
            bivector_val=bivector_val,
            blade_u=u,
            blade_v=v,
            is_rotor=True,
        )

    def _multiply_vrv(self, other: Self) -> Self:
        # VECTOR * ROTOR -> VECTOR
        a = self.vector
        s = other.scalar
        beta = other.bivector_val
        u, v = other.blade_u, other.blade_v

        if u is None or v is None:
            return self._build_from_ref(
                vector=a * s,
                is_rotor=False,
            )

        # Magnitude of the rotor: r = sqrt(s^2 + beta^2)
        r2 = (
            (s.square().sub_(beta.square()))
            if self.split_sign
            else (s.square().add_(beta.square()))
        )
        r = r2.abs().sqrt().clamp_min(self.eps)

        a_perp, (a_u, a_v) = self._strip_components(a, u, v, return_sums=True)
        rot_u = s * a_u
        rot_u = (rot_u.add_ if self.split_sign else rot_u.sub_)(beta * a_v)
        rot_v = (s * a_v).add_(beta * a_u)

        # a_perp is scaled by the rotor's magnitude r so the entire vector scales uniformly!
        vec_out = (u * rot_u).add_(v * rot_v).add_(a_perp * r)
        return self._build_from_ref(vector=vec_out, is_rotor=False)

    def _multiply_rvv(self, other: Self) -> Self:
        # ROTOR * VECTOR -> VECTOR
        b = other.vector
        s = self.scalar
        beta = self.bivector_val
        u, v = self.blade_u, self.blade_v

        if u is None or v is None:
            return self._build_from_ref(vector=b * s, is_rotor=False)

        r2 = (
            (s.square() - beta.square())
            if self.split_sign
            else (s.square() + beta.square())
        )
        r = r2.abs().sqrt_().clamp_min_(self.eps)

        b_perp, (b_u, b_v) = self._strip_components(b, u, v, return_sums=True)
        rot_u = s * b_u + beta * b_v
        rot_v = s * b_v
        rot_v = (rot_v.add_ if self.split_sign else rot_v.sub_)(beta * b_u)

        vec_out = (u * rot_u).add_(v * rot_v).add_(b_perp * r)
        return self._build_from_ref(vector=vec_out, is_rotor=False)

    def _multiply_rrr(self, other: Self) -> Self:
        # ROTOR * ROTOR -> ROTOR
        s1, b1 = self.scalar, self.bivector_val
        s2, b2 = other.scalar, other.bivector_val
        u1, v1 = self.blade_u, self.blade_v
        u2, v2 = other.blade_u, other.blade_v

        # 1. Trivial dilation fallback if blades are missing
        if not all(val is not None for val in (u1, v1, u2, v2)):
            new_bv_val = s1 * b2 if u1 is None or v1 is None else b1 * s2
            return self._build_from_ref(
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
            return self._build_from_ref(
                scalar=coplanar_s,
                bivector_val=coplanar_b * plane_det.sign(),
                blade_u=u1,
                blade_v=v1,
            )

        # 3. Non-coplanar composition:
        # Instead of tracking only u2, rotate the ENTIRE frame (u2, v2) through R1!
        # Both calls use _multiply_vrv (Vector * Rotor -> Vector), which is exact.
        h_u2 = self._build_from_ref(vector=u2, is_rotor=False)
        h_v2 = self._build_from_ref(vector=v2, is_rotor=False)
        u2_rot = (h_u2 * self).vector
        v2_rot = (h_v2 * self).vector

        # The net rotation plane is the dominant 2-blade of the transformed frame:
        # Gram-Schmidt on (u2_rot, v2_rot) yields the exact rotated plane!
        net_u = u2_rot / torch.linalg.norm(
            u2_rot,
            dim=-1,
            keepdim=True,
        ).clamp_min_(self.eps)
        v_perp = self._strip_components(v2_rot, net_u)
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
            coplanar_b * plane_det.sign(),
            non_coplanar_b,
        )
        final_u = torch.where(is_coplanar, u1, net_u)
        final_v = torch.where(is_coplanar, v1, net_v)

        return self._build_from_ref(
            scalar=final_s,
            bivector_val=final_b,
            blade_u=final_u,
            blade_v=final_v,
            is_rotor=True,
        )

    def multiply(self, other: Self | torch.Tensor | float) -> Self:
        # The Clifford Geometric Product: a * b = a . b + a ^ b.
        sval = self.get_scalar_value(other)
        if sval is not None:
            return self._build_from_ref(
                scalar=self.scalar * other,
                vector=self.vector * other,
                bivector_val=self.bivector_val * other,
                blade_u=self.blade_u,
                blade_v=self.blade_v,
            )
        if isinstance(other, torch.Tensor):
            other = self.__class__(other, target_dim=self.target_dim, eps=self.eps)

        handlers = {
            (False, False): self._multiply_vvr,
            (False, True): self._multiply_vrv,
            (True, False): self._multiply_rvv,
            (True, True): self._multiply_rrr,
        }
        return handlers[(self.is_rotor, other.is_rotor)](other)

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
        if not self.is_rotor:
            # Pure vector power: scales magnitude by t
            norm_v = torch.linalg.norm(
                self.vector,
                dim=-1,
                keepdim=True,
            ).clamp_min_(self.eps)
            new_v = self.vector * (norm_v.pow(t).div_(norm_v))
            return self._build_from_ref(
                scalar=self.scalar.clone(),
                vector=new_v,
                bivector_val=self.bivector_val.clone(),
            )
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

        return self._build_from_ref(
            scalar=new_scalar,
            bivector_val=new_bv_val,
            blade_u=self.blade_u,
            blade_v=self.blade_v,
        )

    def mean(self, dim: tuple[int, ...] | int | None = None) -> Self:
        if not self.is_rotor:
            # Grade-1 Vector: Standard spatial/batch barycenter
            return self._build_from_ref(
                scalar=self.scalar.mean(dim=dim, keepdim=True),
                vector=self.vector.mean(dim=dim, keepdim=True),
                bivector_val=torch.zeros_like(self.bivector_val),
            )
        # For rotors, a linear mean of angles or circular mean is required.
        # Alternatively, average the scalar and bivector components:
        s = self.scalar.mean(dim=dim, keepdim=True)
        b = self.bivector_val.mean(dim=dim, keepdim=True)
        # Normalize to keep on the unit rotor manifold if desired:
        r = (s**2).add_(b**2).sqrt_().clamp_min_(self.eps)
        return self._build_from_ref(
            scalar=s / r,
            vector=torch.zeros_like(self.vector),
            bivector_val=b / r,
            blade_u=self.blade_u,
            blade_v=self.blade_v,
        )

    def var(self, dim: tuple[int, ...] | int | None = None) -> torch.Tensor:
        if self.is_rotor:
            # Angular variance
            theta = self.angle()
            mean_theta = theta.mean(dim=dim, keepdim=True)
            return theta.sub_(mean_theta).pow_(2).mean(dim=dim, keepdim=True)

        # Grade-1 Vector: Total energy variance (trace of covariance)
        if dim is None:
            ndim = self.vector_tensor.ndim
            dim = 0 if ndim < 3 else tuple(range(1, ndim - 1))
        diff = self.vector - self.vector.mean(dim=dim, keepdim=True)
        return diff.pow_(2).sum(dim=-1, keepdim=True).mean(dim=dim, keepdim=True)

    def std(self, dim: tuple[int, ...] | int | None = None) -> torch.Tensor:
        return self.var(dim=dim).sqrt_()

    def _get_reduction_dims(self, dim: tuple[int, ...] | int | None) -> tuple[int, ...]:
        if dim is not None:
            return (dim,) if isinstance(dim, int) else dim
        # Default: reduce over all dimensions EXCEPT the target dimension (-1)
        ndim = self.vector.ndim if not self.is_rotor else self.scalar.ndim
        return tuple(range(1 if ndim > 2 else 0, ndim - 1))

    def centered(
        self,
        strength: float = 1.0,
        dim: tuple[int, ...] | int | None = None,
    ) -> Self:
        """Centers the representation across batch/spatial dimensions.

        - For Vectors: Shifts the spatial mean vector toward zero.
        - For Rotors: Shifts the circular mean rotation angle toward zero.
        """
        if strength == 0.0:
            return self.clone()

        red_dims = self._get_reduction_dims(dim)

        if not self.is_rotor:
            mean_vec = self.vector.mean(dim=red_dims, keepdim=True)
            return self._build_from_ref(
                scalar=self.scalar.clone(),
                vector=self.vector - (strength * mean_vec),
                bivector_val=self.bivector_val.clone(),
                blade_u=self.blade_u,
                blade_v=self.blade_v,
            )

        # Rotor centering: circular angle shift
        theta = self.angle()
        # Circular mean angle using average phasor
        mean_s = self.scalar.mean(dim=red_dims, keepdim=True)
        mean_b = self.bivector_val.mean(dim=red_dims, keepdim=True)
        mean_theta = torch.atan2(mean_b, mean_s)

        new_theta = theta - (strength * mean_theta)

        # Preserve magnitude r while updating angle
        r = (
            (self.scalar.square() + self.bivector_val.square())
            .sqrt()
            .clamp_min(self.eps)
        )
        new_scalar = r * (new_theta.cosh() if self.split_sign else new_theta.cos())
        new_bv_val = r * (new_theta.sinh() if self.split_sign else new_theta.sin())

        return self._build_from_ref(
            scalar=new_scalar,
            bivector_val=new_bv_val,
            blade_u=self.blade_u,
            blade_v=self.blade_v,
        )

    def normalize_std(
        self,
        strength: float = 1.0,
        dim: tuple[int, ...] | int | None = None,
    ) -> Self:
        """Normalizes the variance/spread across batch/spatial dimensions.

        - For Vectors: Scales energy variance (trace of covariance) to 1.0.
        - For Rotors: Scales angular standard deviation around the circular mean.
        """
        if strength == 0.0:
            return self.clone()

        red_dims = self._get_reduction_dims(dim)

        if not self.is_rotor:
            # Energy variance: E[||v - mean||^2]
            mean_vec = self.vector.mean(dim=red_dims, keepdim=True)
            diff = self.vector - mean_vec
            var = (
                diff.square().sum(dim=-1, keepdim=True).mean(dim=red_dims, keepdim=True)
            )
            std = var.sqrt().clamp_min(self.eps)

            # Continuous Lie scaling: std^(-strength)
            scale = std.pow(-strength)
            new_vector = mean_vec + (diff * scale)

            return self._build_from_ref(
                scalar=self.scalar.clone(),
                vector=new_vector,
                bivector_val=self.bivector_val.clone(),
                blade_u=self.blade_u,
                blade_v=self.blade_v,
            )

        # Rotor std normalization: scale angular deviation
        theta = self.angle()
        mean_s = self.scalar.mean(dim=red_dims, keepdim=True)
        mean_b = self.bivector_val.mean(dim=red_dims, keepdim=True)
        mean_theta = torch.atan2(mean_b, mean_s)

        # Angular deviation wrapped to [-pi, pi]
        delta_theta = (theta - mean_theta + torch.pi) % (2.0 * torch.pi) - torch.pi
        ang_var = delta_theta.square().mean(dim=red_dims, keepdim=True)
        ang_std = ang_var.sqrt().clamp_min(self.eps)

        scale = ang_std.pow(-strength)
        new_theta = mean_theta + (delta_theta * scale)

        r = (
            (self.scalar.square() + self.bivector_val.square())
            .sqrt()
            .clamp_min(self.eps)
        )
        new_scalar = r * (new_theta.cosh() if self.split_sign else new_theta.cos())
        new_bv_val = r * (new_theta.sinh() if self.split_sign else new_theta.sin())

        return self._build_from_ref(
            scalar=new_scalar,
            bivector_val=new_bv_val,
            blade_u=self.blade_u,
            blade_v=self.blade_v,
        )

    def angle(self) -> torch.Tensor:
        # Returns the rotation angle theta in radians.
        if not self.is_rotor:
            raise ValueError("Angle is only defined for Rotors / relative differences.")
        return torch.atan2(self.bivector_val, self.scalar)

    def with_angle(self, new_angle: torch.Tensor) -> Self:
        # Reconstructs the rotor with a new angle, preserving the rotation plane.
        if not self.is_rotor:
            raise ValueError(
                "with_angle is only defined for Rotors / relative differences.",
            )

        new_scalar = new_angle.cosh() if self.split_sign else new_angle.cos()
        new_beta = new_angle.sinh() if self.split_sign else new_angle.sin()

        return self._build_from_ref(
            scalar=new_scalar,
            vector=torch.zeros_like(self.vector),
            bivector_val=new_beta,
            blade_u=self.blade_u,
            blade_v=self.blade_v,
        )

    def to_vector(self, reference: Self | None = None) -> Self:
        # Converts a Rotor/Bivector twist into a physical Vector perturbation.
        # If already a Vector, returns self.
        if not self.is_rotor:
            return self

        # If it has a defined rotation plane, the twist vector points along blade_v
        if self.blade_v is not None:
            # Vector pointing 90 degrees away in the plane, scaled by bivector magnitude
            twist_vec = self.bivector_val * self.blade_v
        elif reference is not None and not reference.is_rotor:
            # Fallback: if no plane is set, scale along the reference vector
            twist_vec = self.scalar * reference.vector
        else:
            twist_vec = torch.zeros_like(self.vector)

        return self._build_from_ref(
            scalar=torch.zeros_like(self.scalar),
            vector=twist_vec,
            bivector_val=torch.zeros_like(self.bivector_val),
            blade_u=None,
            blade_v=None,
            is_rotor=False,
        )

    def apply(
        self,
        op: Callable[..., torch.Tensor],
        *args: Any,
        elementwise: bool = False,
        **kwargs: Any,
    ) -> Self:
        # 1. ROTORS: Exact 2D complex subalgebra (scalar + i * bivector)
        if self.is_rotor:
            z = torch.complex(self.scalar, self.bivector_val)
            w = op(z, *args, **kwargs)
            return self._build_from_ref(
                scalar=w.real,
                vector=torch.zeros_like(self.vector),
                bivector_val=w.imag,
                blade_u=self.blade_u,
                blade_v=self.blade_v,
            )

        # 2. VECTORS: Elementwise operation across channels
        if elementwise:
            return self._build_from_ref(
                scalar=self.scalar.clone(),
                vector=op(self.vector, *args, **kwargs),
                bivector_val=self.bivector_val.clone(),
                is_rotor=False,
            )

        # 3. VECTORS (Polar): Transforms magnitude, preserves direction
        norm_v = torch.linalg.norm(
            self.vector,
            dim=-1,
            keepdim=True,
        ).clamp_min_(self.eps)
        u = self.vector / norm_v
        new_vector = u.mul_(op(norm_v, *args, **kwargs))
        return self._build_from_ref(
            scalar=self.scalar.clone(),
            vector=new_vector,
            bivector_val=self.bivector_val.clone(),
            is_rotor=False,
        )
