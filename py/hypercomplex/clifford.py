from __future__ import annotations

import math
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple, Self

import torch

from ..utils import get_eps
from .base import Hypercomplex, gramschmidt_project, strip_components

if TYPE_CHECKING:
    from collections.abc import Callable

_DEFAULT_COPLANAR_THRESHOLD = 0.99998
_DEFAULT_EPS = 1e-06
_CURVATURE_ZERO_TOL = 1e-08


class CliffordVector(NamedTuple):
    vector: torch.Tensor
    curvature: float = -1.0
    eps: float = _DEFAULT_EPS
    coplanar_threshold: float = _DEFAULT_COPLANAR_THRESHOLD

    @property
    def is_rotor(self) -> bool:
        return False

    @property
    def shape(self) -> torch.Size:
        return self.vector.shape

    @property
    def device(self) -> torch.device:
        return self.vector.device

    @property
    def dtype(self) -> torch.dtype:
        return self.vector.dtype

    @property
    def ndim(self) -> int:
        return self.vector.ndim

    @property
    def imag(self) -> Self:
        return self

    @property
    def imag_unit(self) -> CliffordRotor:
        v = self.vector
        if v.shape[-1] < 2:
            raise ValueError("imag_unit requires vector dimension >= 2")
        raw_norm = torch.linalg.norm(v, dim=-1, keepdim=True)
        is_zero = raw_norm < self.eps
        u = v / raw_norm.clamp_min(self.eps)
        if is_zero.any():
            fallback_u = torch.zeros_like(u)
            fallback_u[..., 0] = 1.0
            u = torch.where(is_zero, fallback_u, u)

        min_idx = u.abs().argmin(dim=-1, keepdim=True)
        e_k = torch.zeros_like(u).scatter_(-1, min_idx, 1.0)
        v_ortho = torch.sub(e_k, (e_k * u).sum(dim=-1, keepdim=True) * u, out=e_k)
        v_ortho /= torch.linalg.norm(v_ortho, dim=-1, keepdim=True).clamp_min_(self.eps)

        return self.new_rotor(
            scalar=torch.zeros_like(raw_norm),
            bivector_val=torch.ones_like(raw_norm),
            blade_u=u,
            blade_v=v_ortho,
        )

    def clone(self) -> Self:
        return self._replace(vector=self.vector.clone())

    def to(self, *args: Any, **kwargs: Any) -> Self:
        return self._replace(vector=self.vector.to(*args, **kwargs))

    def norm_squared(self) -> torch.Tensor:
        norm = self.vector.square().sum(dim=-1, keepdim=True)
        return norm.clamp_min_(self.eps)

    def new_rotor(self, **kwargs: Any) -> CliffordRotor:
        kwargs = {
            "eps": self.eps,
            "curvature": self.curvature,
            "coplanar_threshold": self.coplanar_threshold,
        } | kwargs
        return CliffordRotor(**kwargs)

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

        raw_norm_a = torch.linalg.norm(a, dim=-1, keepdim=True)
        norm_a = raw_norm_a.clamp_min(self.eps)
        norm_b = torch.linalg.norm(b, dim=-1, keepdim=True).clamp_min_(self.eps)
        is_zero_a = raw_norm_a < self.eps
        u = a / norm_a
        if is_zero_a.any():
            fallback_u = torch.zeros_like(u)
            fallback_u[..., 0] = 1.0
            u = torch.where(is_zero_a, fallback_u, u)

        # Two-pass Gram-Schmidt eliminates parallel rounding residuals along u
        v_perp = strip_components(strip_components(b, u, dim=-1), u, dim=-1)
        norm_v = torch.linalg.norm(v_perp, dim=-1, keepdim=True)

        dim_scale = max(16.0, float(a.shape[-1]))
        is_collinear = norm_v < (norm_b * (self.eps * dim_scale))
        if is_collinear.any():
            min_idx = u.abs().argmin(dim=-1, keepdim=True)
            e_k = torch.zeros_like(u).scatter_(-1, min_idx, 1.0)
            v_ortho = e_k - (e_k * u).sum(dim=-1, keepdim=True) * u
            v_ortho_norm = torch.linalg.norm(
                v_ortho,
                dim=-1,
                keepdim=True,
            ).clamp_min_(self.eps)

            v = torch.where(
                is_collinear,
                v_ortho.div_(v_ortho_norm),
                v_perp.div_(norm_v.clamp_min(self.eps)),
            )
            norm_v = torch.where(is_collinear, 0.0, norm_v)
        else:
            v = v_perp.div_(norm_v.clamp_min_(self.eps))

        scalar = (a * b).sum(dim=-1, keepdim=True)
        bivector_val = raw_norm_a * norm_v

        return self.new_rotor(
            scalar=scalar,
            bivector_val=bivector_val,
            blade_u=u.expand_as(v),
            blade_v=v,
        )

    def _multiply_vrv(self, other: CliffordRotor) -> Self:
        # VECTOR * ROTOR -> VECTOR
        a = self.vector
        s = other.scalar
        beta = other.bivector_val
        u, v = other.blade_u, other.blade_v

        if u is None or v is None:
            return self._replace(vector=a * s)

        kappa = self.curvature

        scale = s.abs()
        scale = torch.maximum(scale, beta.abs(), out=scale).clamp_min_(self.eps)
        r = (
            (s / scale)
            .square_()
            .sub_((beta / scale).square_().mul_(kappa))
            .abs_()
            .sqrt_()
            .mul_(scale)
            .clamp_min_(self.eps)
        )

        sums = []
        a_perp = strip_components(a, u, v, sums=sums, dim=-1)
        a_u, a_v = sums
        rot_v = (s * a_v).add_(beta * a_u)
        rot_u = (s * a_u).add_(beta * a_v.mul_(kappa))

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

    def __pow__(self, t: float | torch.Tensor | CliffordRotor) -> Self:
        norm_v = torch.linalg.norm(
            self.vector,
            dim=-1,
            keepdim=True,
        ).clamp_min_(self.eps)
        if isinstance(t, CliffordRotor):
            u = self._replace(vector=self.vector / norm_v)
            rot = (t * norm_v.log_()).apply(torch.exp)
            return u * rot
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
        if strength == 0.0:
            return self
        if dim is None:
            dim = tuple(range(1 if self.ndim > 2 else 0, self.ndim - 1))
        if not dim and dim != 0:
            return self

        mean_vec = self.vector.mean(dim=dim, keepdim=True)
        if strength != 1.0:
            mean_vec = mean_vec * strength
        return self._replace(vector=self.vector - mean_vec)

    def normalize_std(
        self,
        *,
        strength: float = 1.0,
        dim: tuple[int, ...] | int | None = None,
    ) -> Self:
        if strength == 0.0:
            return self
        if dim is None:
            dim = tuple(range(1 if self.ndim > 2 else 0, self.ndim - 1))
        if not dim and dim != 0:
            return self

        mean_vec = self.vector.mean(dim=dim, keepdim=True)
        diff = self.vector - mean_vec
        var = diff.square().sum(dim=-1, keepdim=True).mean(dim=dim, keepdim=True)
        std = var.sqrt_().clamp_min_(self.eps)

        scale = std.pow_(-strength)
        new_vector = diff.mul_(scale).add_(mean_vec)
        return self._replace(vector=new_vector)


class CliffordRotor(NamedTuple):
    scalar: torch.Tensor
    bivector_val: torch.Tensor
    curvature: float = -1.0
    blade_u: torch.Tensor | None = None
    blade_v: torch.Tensor | None = None
    eps: float = _DEFAULT_EPS
    coplanar_threshold: float = _DEFAULT_COPLANAR_THRESHOLD

    @property
    def is_rotor(self) -> bool:
        return True

    @property
    def shape(self) -> torch.Size:
        return self.scalar.shape

    @property
    def device(self) -> torch.device:
        return self.scalar.device

    @property
    def dtype(self) -> torch.dtype:
        return self.scalar.dtype

    @property
    def ndim(self) -> int:
        return self.scalar.ndim

    @property
    def imag(self) -> Self:
        return self._replace(scalar=torch.zeros_like(self.scalar))

    @property
    def imag_unit(self) -> Self:
        return self._replace(
            scalar=torch.zeros_like(self.scalar),
            bivector_val=torch.ones_like(self.bivector_val),
        )

    def clone(self) -> Self:
        return self.__class__(
            *(val.clone() if isinstance(val, torch.Tensor) else val for val in self),
        )

    def to(self, *args: Any, **kwargs: Any) -> Self:
        return self.__class__(
            *(
                val.to(*args, **kwargs) if isinstance(val, torch.Tensor) else val
                for val in self
            ),
        )

    def norm_squared(self) -> torch.Tensor:
        total = self.scalar.square().sub_(
            self.bivector_val.square().mul_(self.curvature),
        )
        return total.abs_().clamp_min_(self.eps)

    def new_vector(self, **kwargs: Any) -> CliffordVector:
        kwargs = {
            "eps": self.eps,
            "curvature": self.curvature,
            "coplanar_threshold": self.coplanar_threshold,
        } | kwargs
        return CliffordVector(**kwargs)

    def reverse(self) -> Self:
        return self._replace(bivector_val=self.bivector_val.neg())

    def __invert__(self) -> Self:
        raw_n2 = self.scalar.square().sub_(
            self.bivector_val.square().mul_(self.curvature),
        )
        sign = torch.where(raw_n2 >= 0, 1.0, -1.0)
        n2 = raw_n2.abs().clamp_min_(self.eps).mul_(sign)
        new_scalar = self.scalar / n2
        new_bv = self.bivector_val / n2.neg_()
        return self._replace(scalar=new_scalar, bivector_val=new_bv)

    def _combine_bivectors_4d(
        self,
        other: Self,
        *,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w_comm: torch.Tensor | None = None,
        tolerance_eps_factor: float = 10.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Combines w1 * B1 + w2 * B2 (+ w_comm * [B1, B2]/2) in the <=4D span of (u1, v1, u2, v2).

        Returns (sigma1, u_out, v_out, plane_det).
        Exact whenever span(u1, v1, u2, v2) has dimension <= 3, and optimal dominant
        simple 2-blade projection in 4D, using O(D) memory.
        """
        u1, v1 = self.blade_u, self.blade_v
        u2, v2 = other.blade_u, other.blade_v
        missing_bv = tuple(tv is None for tv in (u1, v1, u2, v2))
        if any(missing_bv):
            errstr = f"Internal error: Function called with missing blades. Unset items (self blade u/v, other blade u/v): {missing_bv}"
            raise RuntimeError(errstr)

        tol = self.eps * tolerance_eps_factor

        # 1. Orthonormalize (u1, v1, u2, v2) -> (e0, e1, e2, e3)
        e0, e1 = u1, v1

        w_u2, (c20, c21) = gramschmidt_project(u2, e0, e1, eps=self.eps)
        n2 = torch.linalg.norm(w_u2, dim=-1, keepdim=True)
        has_e2 = n2 > tol
        e2 = torch.where(has_e2, w_u2 / n2.clamp_min(self.eps), 0.0)
        c22 = torch.where(has_e2, n2, 0.0)

        w_v2, (c30, c31, c32) = gramschmidt_project(v2, e0, e1, e2, eps=self.eps)
        n3 = torch.linalg.norm(w_v2, dim=-1, keepdim=True)
        has_e3 = n3 > tol
        e3 = torch.where(has_e3, w_v2 / n3.clamp_min(self.eps), 0.0)
        c33 = torch.where(has_e3, n3, 0.0)

        plane_det = (c20 * c31).sub_(c30 * c21)

        # 2. Build 4x4 skew-symmetric matrices M1, M2 in the (e0, e1, e2, e3) basis
        zeros = torch.zeros_like(c20)
        u2_4 = torch.cat((c20, c21, c22, zeros), dim=-1)
        v2_4 = torch.cat((c30, c31, c32, c33), dim=-1)
        m2 = (u2_4.unsqueeze(-1) * v2_4.unsqueeze(-2)).sub_(
            v2_4.unsqueeze(-1) * u2_4.unsqueeze(-2),
        )

        m1 = torch.zeros_like(m2)
        m1[..., 0, 1] = 1.0
        m1[..., 1, 0] = -1.0

        a_mat = (w1.unsqueeze(-1) * m1).add_(w2.unsqueeze(-1) * m2)
        if w_comm is not None:
            comm = (m1 @ m2).sub_(m2 @ m1)
            a_mat += comm.mul_(w_comm.unsqueeze(-1))

        # 3. Closed-form 4x4 skew-symmetric spectral decomposition
        a01, a02, a03 = a_mat[..., 0, 1], a_mat[..., 0, 2], a_mat[..., 0, 3]
        a12, a13, a23 = a_mat[..., 1, 2], a_mat[..., 1, 3], a_mat[..., 2, 3]

        f = sum(tv**2 for tv in (a01, a02, a03, a12, a13, a23))
        pf = (a01 * a23).sub_(a02 * a13).add_(a03 * a12)
        delta = (f**2).sub_(pf.square_().mul_(4.0)).relu_().sqrt_()

        sigma1_sq = (f + delta).mul_(0.5)
        sigma2_sq = (f - delta).relu_().mul_(0.5)
        sigma1 = sigma1_sq.sqrt_().unsqueeze(-1)

        # K = A^T A = -(A @ A); P_scaled = K - sigma2^2 * I
        k_mat = (a_mat @ a_mat).neg_()
        eye4 = torch.eye(4, device=a_mat.device, dtype=a_mat.dtype)
        p_mat = k_mat - sigma2_sq[..., None, None] * eye4

        is_distinct = delta > f.mul_(1e-05).add_(self.eps**2)
        best_p_idx = p_mat.diagonal(dim1=-2, dim2=-1).argmax(dim=-1, keepdim=True)
        best_k_idx = k_mat.diagonal(dim1=-2, dim2=-1).argmax(dim=-1, keepdim=True)
        col_idx = torch.where(is_distinct.unsqueeze(-1), best_p_idx, best_k_idx)

        idx_4 = col_idx.unsqueeze(-2).expand(*a_mat.shape[:-1], 1)
        u_from_p = p_mat.gather(-1, idx_4).squeeze(-1)
        u_from_a = a_mat.gather(-1, idx_4).squeeze(-1)
        u_raw = torch.where(is_distinct.unsqueeze(-1), u_from_p, u_from_a)

        u_norm = torch.linalg.norm(u_raw, dim=-1, keepdim=True)
        is_zero_bv = sigma1 < tol

        fallback_u4 = torch.zeros_like(u_raw)
        fallback_u4[..., 0] = 1.0
        u_4 = torch.where(
            (u_norm < self.eps).bitwise_or_(is_zero_bv),
            fallback_u4,
            u_raw / u_norm.clamp_min_(self.eps),
        )

        # v_4 = (u_4^T @ A) / sigma1 (orientation-preserving)
        v_raw = (u_4.unsqueeze(-2) @ a_mat).squeeze(-2)
        v_norm = torch.linalg.norm(v_raw, dim=-1, keepdim=True)
        fallback_v4 = torch.zeros_like(v_raw)
        fallback_v4[..., 1] = 1.0
        v_4 = torch.where(
            (v_norm < self.eps).bitwise_or_(is_zero_bv),
            fallback_v4,
            v_raw / v_norm.clamp_min(self.eps),
        )

        # 4. Lift back to R^D
        u_out = sum(
            u_4[..., idx : idx + 1] * ev for idx, ev in enumerate((e0, e1, e2, e3))
        )
        v_out = sum(
            v_4[..., idx : idx + 1] * ev for idx, ev in enumerate((e0, e1, e2, e3))
        )
        return sigma1, u_out, v_out, plane_det

    def _add_sub_rotor(self, other: Self, *, subtract: bool) -> Self:
        s_out = self.scalar - other.scalar if subtract else self.scalar + other.scalar
        b1 = self.bivector_val
        b2 = -other.bivector_val if subtract else other.bivector_val

        if self.blade_u is None or self.blade_v is None:
            return self._replace(
                scalar=s_out,
                bivector_val=b2,
                blade_u=other.blade_u,
                blade_v=other.blade_v,
            )
        if other.blade_u is None or other.blade_v is None:
            return self._replace(scalar=s_out, bivector_val=b1)

        sigma1, u_out, v_out, _ = self._combine_bivectors_4d(other, w1=b1, w2=b2)
        return self._replace(
            scalar=s_out,
            bivector_val=sigma1,
            blade_u=u_out,
            blade_v=v_out,
        )

    def __add__(self, other: Self | torch.Tensor | float) -> Self:
        if isinstance(other, self.__class__):
            return self._add_sub_rotor(other, subtract=False)
        return self._replace(scalar=self.scalar + other)

    def __sub__(self, other: Self | torch.Tensor | float) -> Self:
        if isinstance(other, self.__class__):
            return self._add_sub_rotor(other, subtract=True)
        return self._replace(scalar=self.scalar - other)

    def _multiply_rvv(self, other: CliffordVector) -> CliffordVector:
        # ROTOR * VECTOR -> VECTOR
        b = other.vector
        s = self.scalar
        beta = self.bivector_val
        u, v = self.blade_u, self.blade_v

        if u is None or v is None:
            return self.new_vector(vector=b * s)

        kappa = self.curvature
        scale = s.abs()
        scale = torch.maximum(scale, beta.abs(), out=scale).clamp_min_(self.eps)
        r = (
            (s / scale)
            .square_()
            .sub_((beta / scale).square_().mul_(kappa))
            .abs_()
            .sqrt_()
            .mul_(scale)
            .clamp_min_(self.eps)
        )

        sums = []
        b_perp = strip_components(b, u, v, sums=sums, dim=-1)
        b_u, b_v = sums
        rot_v = (s * b_v).sub_(beta * b_u)
        rot_u = (s * b_u).sub_(beta * b_v.mul_(kappa))

        vec_out = (u * rot_u).add_(v * rot_v).add_(b_perp * r)
        return self.new_vector(vector=vec_out)

    def _multiply_rrr(self, other: Self) -> Self:
        # ROTOR * ROTOR -> ROTOR
        s1, b1 = self.scalar, self.bivector_val
        s2, b2 = other.scalar, other.bivector_val
        u1, v1 = self.blade_u, self.blade_v
        u2, v2 = other.blade_u, other.blade_v

        # 1. Trivial dilation fallback if blades are missing
        if u1 is None or v1 is None or u2 is None or v2 is None:
            new_bv_val = s1 * b2 if u1 is None or v1 is None else b1 * s2
            return self._replace(
                scalar=s1 * s2,
                bivector_val=new_bv_val,
                blade_u=u2 if u1 is None else u1,
                blade_v=v2 if v1 is None else v1,
            )

        # 2. Check plane alignment: det = <u1 ^ v1, u2 ^ v2>
        use_coplanar_fastpath = self.coplanar_threshold > 0.0
        if use_coplanar_fastpath:
            dot_u1_u2 = (u1 * u2).sum(dim=-1, keepdim=True)
            dot_v1_v2 = (v1 * v2).sum(dim=-1, keepdim=True)
            dot_u1_v2 = (u1 * v2).sum(dim=-1, keepdim=True)
            dot_v1_u2 = (v1 * u2).sum(dim=-1, keepdim=True)
            plane_det = (dot_u1_u2 * dot_v1_v2).sub_(dot_u1_v2 * dot_v1_u2)

            is_coplanar = plane_det.abs() > self.coplanar_threshold

            b2_aligned = b2 * plane_det.sign()
            coplanar_s = (s1 * s2).add_(b1 * b2_aligned * self.curvature)
            coplanar_b = (s1 * b2_aligned).add_(b1 * s2)

            if is_coplanar.all():
                return self._replace(
                    scalar=coplanar_s,
                    bivector_val=coplanar_b,
                    blade_u=u1,
                    blade_v=v1,
                )

        # 3. Non-coplanar composition in the <=4D span of (u1, v1, u2, v2)
        non_coplanar_b, net_u, net_v, det_m = self._combine_bivectors_4d(
            other,
            w1=s2 * b1,
            w2=s1 * b2,
            w_comm=b1 * b2,
        )
        non_coplanar_s = (s1 * s2).add_(b1 * b2 * det_m * self.curvature)

        if not use_coplanar_fastpath:
            return self._replace(
                scalar=non_coplanar_s,
                bivector_val=non_coplanar_b,
                blade_u=net_u,
                blade_v=net_v,
            )

        return self._replace(
            scalar=torch.where(is_coplanar, coplanar_s, non_coplanar_s),
            bivector_val=torch.where(is_coplanar, coplanar_b, non_coplanar_b),
            blade_u=torch.where(is_coplanar, u1, net_u),
            blade_v=torch.where(is_coplanar, v1, net_v),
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

    def _pow_hyperbolic(self, t: float | torch.Tensor) -> Self:
        if isinstance(t, (int, float)) and float(t).is_integer() and t >= 0:
            return self.apply(torch.pow, t)

        omega = math.sqrt(self.curvature)
        s = self.scalar
        b_scaled = self.bivector_val if omega == 1.0 else self.bivector_val * omega
        lam_p = s + b_scaled
        lam_m = s - b_scaled
        is_timelike_pos = (lam_p > self.eps).bitwise_and_(lam_m > self.eps)

        safe_lp = lam_p.clamp_min(self.eps)
        safe_lm = lam_m.clamp_min(self.eps)
        lp_t, lm_t = safe_lp**t, safe_lm**t
        timelike_s = (lp_t + lm_t).mul_(0.5)
        timelike_b = lp_t.sub_(lm_t).mul_(0.5 / omega)

        if is_timelike_pos.all():
            return self._replace(scalar=timelike_s, bivector_val=timelike_b)

        theta = torch.atan2(b_scaled, s).mul_(t)
        r = s.square().add_(b_scaled.square()).sqrt_().clamp_min_(self.eps).pow_(t)
        fallback_s = theta.cos().mul_(r)
        fallback_b = theta.sin_().mul_(r / omega)

        return self._replace(
            scalar=torch.where(is_timelike_pos, timelike_s, fallback_s),
            bivector_val=torch.where(is_timelike_pos, timelike_b, fallback_b),
        )

    def _pow_rotor(self, other: Self) -> Self:
        kappa = self.curvature
        if kappa <= _CURVATURE_ZERO_TOL:
            return (self.apply(torch.log) * other).apply(torch.exp)

        omega = math.sqrt(kappa)
        s = self.scalar
        b_scaled = self.bivector_val if omega == 1.0 else self.bivector_val * omega
        is_timelike_pos = (s + b_scaled > self.eps).bitwise_and_(
            s - b_scaled > self.eps,
        )
        if is_timelike_pos.all():
            return (self.apply(torch.log) * other).apply(torch.exp)

        safe_self = self._replace(
            scalar=s.masked_fill(is_timelike_pos, 1.0),
            bivector_val=self.bivector_val.masked_fill(is_timelike_pos, 0.0),
        )
        log_hyp = safe_self.apply(torch.log)
        log_fb = self.apply(torch.log, curvature_aware=False)
        log_r = self._replace(
            scalar=torch.where(is_timelike_pos, log_hyp.scalar, log_fb.scalar),
            bivector_val=torch.where(
                is_timelike_pos,
                log_hyp.bivector_val,
                log_fb.bivector_val,
            ),
        )
        return (log_r * other).apply(torch.exp)

    def __pow__(self, t: float | torch.Tensor | Self) -> Self:  # noqa: PLR0911
        if isinstance(t, (int, float)) and t == 1.0:
            return self
        if isinstance(t, self.__class__):
            return self._pow_rotor(t)

        kappa = self.curvature
        if kappa > _CURVATURE_ZERO_TOL:
            return self._pow_hyperbolic(t)
        if abs(kappa) <= _CURVATURE_ZERO_TOL:
            if isinstance(t, (int, float)) and float(t).is_integer() and t >= 0:
                return self.apply(torch.pow, t)
            s, beta = self.scalar, self.bivector_val
            is_pos = s > self.eps
            safe_s = s.clamp_min(self.eps)
            dual_s = safe_s.pow(t)
            dual_b = beta * (t * safe_s.pow(t - 1.0))
            if is_pos.all():
                return self._replace(scalar=dual_s, bivector_val=dual_b)
            theta = torch.atan2(beta, s).mul_(t)
            r = s.square().add_(beta.square()).sqrt_().clamp_min_(self.eps).pow_(t)
            return self._replace(
                scalar=torch.where(is_pos, dual_s, theta.cos().mul_(r)),
                bivector_val=torch.where(is_pos, dual_b, theta.sin_().mul_(r)),
            )

        omega = math.sqrt(-kappa)
        s = self.scalar
        b_scaled = self.bivector_val if omega == 1.0 else self.bivector_val * omega
        new_theta = torch.atan2(b_scaled, s).mul_(t)
        new_r = s.square().add_(b_scaled.square()).sqrt_().clamp_min_(self.eps).pow_(t)
        return self._replace(
            scalar=new_theta.cos().mul_(new_r),
            bivector_val=new_theta.sin_().mul_(new_r / omega),
        )

    def apply_hyperbolic(
        self,
        op: Callable[..., torch.Tensor],
        *args: Any,
        omega: float = 1.0,
        **kwargs: Any,
    ) -> Self:
        b = self.bivector_val if omega == 1.0 else self.bivector_val * omega
        lam = torch.stack((self.scalar + b, self.scalar - b), dim=0)
        out = op(lam, *args, **kwargs)
        fp, fm = out[0], out[1]
        new_scalar = (fp + fm).mul_(0.5)
        new_bv = fp.sub_(fm).mul_(0.5 / omega)
        return self._replace(scalar=new_scalar, bivector_val=new_bv)

    def apply(
        self,
        op: Callable[..., torch.Tensor],
        *args: Any,
        curvature_aware: bool = True,
        **kwargs: Any,
    ) -> Self:
        kappa = self.curvature if curvature_aware else -1.0
        if abs(kappa) <= _CURVATURE_ZERO_TOL:
            # Parabolic / dual numbers: f(s + b*B) = f(s) + f'(s)*b*B
            h = max(self.eps, 1e-4)
            w = op(
                torch.complex(self.scalar, torch.full_like(self.scalar, h)),
                *args,
                **kwargs,
            )
            return self._replace(
                scalar=w.real,
                bivector_val=self.bivector_val * (w.imag / h),
            )
        if kappa > 0.0:
            return self.apply_hyperbolic(
                op,
                *args,
                omega=math.sqrt(kappa),
                **kwargs,
            )
        omega = math.sqrt(-kappa)
        b = self.bivector_val if omega == 1.0 else self.bivector_val * omega
        z = torch.complex(self.scalar, b)
        w = op(z, *args, **kwargs)
        new_bv = w.imag if omega == 1.0 else w.imag / omega
        return self._replace(scalar=w.real, bivector_val=new_bv)

    def angle(self) -> torch.Tensor:
        if self.curvature < -_CURVATURE_ZERO_TOL:
            omega = math.sqrt(-self.curvature)
            if omega != 1.0:
                return torch.atan2(self.bivector_val * omega, self.scalar).div_(omega)
        return torch.atan2(self.bivector_val, self.scalar)

    def _hyperbolic_rapidity(self, omega: float = 1.0) -> torch.Tensor:
        s = self.scalar
        b = self.bivector_val if omega == 1.0 else self.bivector_val * omega
        abs_s, abs_b = s.abs(), b.abs()
        safe_s = torch.where(abs_s > self.eps, s, self.eps)
        safe_b = torch.where(abs_b > self.eps, b, self.eps)
        is_timelike = abs_s > (abs_b + self.eps)
        is_spacelike = abs_b > (abs_s + self.eps)
        limit = 1.0 - self.eps
        return torch.where(
            is_timelike,
            (b / safe_s).clamp_(-limit, limit).atanh_(),
            torch.where(
                is_spacelike,
                (s / safe_b).clamp_(-limit, limit).atanh_(),
                0.0,
            ),
        )

    def centered(
        self,
        *,
        strength: float = 1.0,
        dim: tuple[int, ...] | int | None = None,
    ) -> Self:
        if strength == 0.0:
            return self
        if dim is None:
            dim = tuple(range(1 if self.ndim > 2 else 0, self.ndim - 1))
        if not dim and dim != 0:
            return self

        s, b = self.scalar, self.bivector_val
        kappa = self.curvature
        if abs(kappa) <= _CURVATURE_ZERO_TOL:
            safe_s = torch.where(s.abs() > self.eps, s, self.eps)
            slope = b / safe_s
            delta = slope.mean(dim=dim, keepdim=True).mul_(-strength)
            return self._replace(scalar=s, bivector_val=b + s * delta)

        if kappa > 0.0:
            omega = math.sqrt(kappa)
            b_scaled = b if omega == 1.0 else b * omega
            phi = self._hyperbolic_rapidity(omega)
            delta = phi.mean(dim=dim, keepdim=True).mul_(-strength)
            c = delta.cosh()
            sh = delta.sinh_()
            new_scalar = (s * c).add_(b_scaled * sh)
            new_b_scaled = (b_scaled * c).add_(s * sh)
            return self._replace(
                scalar=new_scalar,
                bivector_val=new_b_scaled if omega == 1.0 else new_b_scaled / omega,
            )

        omega = math.sqrt(-kappa)
        b_scaled = b if omega == 1.0 else b * omega
        mean_s = s.mean(dim=dim, keepdim=True)
        mean_b = b_scaled.mean(dim=dim, keepdim=True)
        theta = torch.atan2(b_scaled, s)
        mean_theta = torch.atan2(mean_b, mean_s)
        if strength != 1.0:
            mean_theta = mean_theta * strength
        new_theta = theta - mean_theta
        r = b_scaled.square().add_(s.square()).sqrt_().clamp_min_(self.eps)
        return self._replace(
            scalar=r * new_theta.cos(),
            bivector_val=(r * new_theta.sin()) / omega,
        )

    def normalize_std(
        self,
        *,
        strength: float = 1.0,
        dim: tuple[int, ...] | int | None = None,
    ) -> Self:
        if strength == 0.0:
            return self
        if dim is None:
            dim = tuple(range(1 if self.ndim > 2 else 0, self.ndim - 1))
        if not dim and dim != 0:
            return self

        s, b = self.scalar, self.bivector_val
        kappa = self.curvature
        if abs(kappa) <= _CURVATURE_ZERO_TOL:
            safe_s = torch.where(s.abs() > self.eps, s, self.eps)
            slope = b / safe_s
            delta_slope = slope - slope.mean(dim=dim, keepdim=True)
            slope_std = (
                delta_slope.square()
                .mean(dim=dim, keepdim=True)
                .sqrt_()
                .clamp_min_(self.eps)
            )
            shift = delta_slope.mul_(slope_std.pow_(-strength).sub_(1.0))
            return self._replace(scalar=s, bivector_val=b + s * shift)

        if kappa > 0.0:
            omega = math.sqrt(kappa)
            b_scaled = b if omega == 1.0 else b * omega
            delta_phi = self._hyperbolic_rapidity(omega)
            delta_phi -= delta_phi.mean(dim=dim, keepdim=True)
            ang_std = (
                delta_phi.square()
                .mean(dim=dim, keepdim=True)
                .sqrt_()
                .clamp_min_(self.eps)
            )
            shift = delta_phi.mul_(ang_std.pow_(-strength).sub_(1.0))
            c = shift.cosh()
            sh = shift.sinh_()
            new_scalar = (s * c).add_(b_scaled * sh)
            new_b_scaled = (b_scaled * c).add_(s * sh)
            return self._replace(
                scalar=new_scalar,
                bivector_val=new_b_scaled if omega == 1.0 else new_b_scaled / omega,
            )

        omega = math.sqrt(-kappa)
        b_scaled = b if omega == 1.0 else b * omega
        mean_s = s.mean(dim=dim, keepdim=True)
        mean_b = b_scaled.mean(dim=dim, keepdim=True)
        theta = torch.atan2(b_scaled, s)
        mean_theta = torch.atan2(mean_b, mean_s)
        delta_theta = (theta - mean_theta + torch.pi) % (2.0 * torch.pi) - torch.pi
        ang_std = (
            delta_theta.square()
            .mean(dim=dim, keepdim=True)
            .sqrt_()
            .clamp_min_(self.eps)
        )
        new_theta = mean_theta + delta_theta * ang_std.pow_(-strength)
        r = b_scaled.square().add_(s.square()).sqrt_().clamp_min_(self.eps)
        return self._replace(
            scalar=r * new_theta.cos(),
            bivector_val=(r * new_theta.sin()) / omega,
        )


CliffordStorage = CliffordVector | CliffordRotor


def _map_storage(
    st: CliffordStorage,
    fn: Callable[[torch.Tensor], torch.Tensor],
) -> CliffordStorage:
    return st.__class__(
        *(fn(val) if isinstance(val, torch.Tensor) else val for val in st),
    )


def _cat_storage(
    a: CliffordStorage,
    b: CliffordStorage,
    dim: int,
) -> CliffordStorage:
    return a.__class__(
        *(
            torch.cat((va, vb), dim=dim)
            if isinstance(va, torch.Tensor) and isinstance(vb, torch.Tensor)
            else va
            for va, vb in zip(a, b, strict=True)
        ),
    )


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
        curvature: float = -1.0,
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
        self.storage = CliffordVector(v, eps=self.eps, curvature=curvature)

    @property
    def is_rotor(self) -> bool:
        return self.storage.is_rotor

    @property
    def device(self) -> torch.device:
        return self.storage.device

    @property
    def dtype(self) -> torch.dtype:
        return self.storage.dtype

    @property
    def real(self) -> torch.Tensor:
        st = self.storage
        if isinstance(st, CliffordRotor):
            return st.scalar
        return torch.zeros((*st.shape[:-1], 1), device=st.device, dtype=st.dtype)

    @property
    def imag(self) -> Self:
        return self._from_storage(self.storage.imag)

    @property
    def imag_unit(self) -> Self:
        return self._from_storage(self.storage.imag_unit)

    @property
    def curvature(self) -> float:
        return self.storage.curvature

    @curvature.setter
    def curvature(self, value: float) -> None:
        self.storage = self.storage._replace(curvature=value)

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
            curvature=self.curvature,
        )

    @classmethod
    def _build(
        cls,
        *,
        target_dim: int,
        eps: float,
        storage: CliffordStorage | None = None,
        scalar: torch.Tensor | None = None,
        vector: torch.Tensor | None = None,
        bivector_val: torch.Tensor | None = None,
        blade_u: torch.Tensor | None = None,
        blade_v: torch.Tensor | None = None,
        is_rotor: bool | None = None,
        curvature: float = -1.0,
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
            obj.storage = CliffordVector(vector, eps=eps, curvature=curvature)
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
            curvature=curvature,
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
            curvature=self.curvature,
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

        if other.ndim == ndim and other.shape[self.target_dim] != 1:
            return None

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
            other = self.__class__(
                other,
                target_dim=self.target_dim,
                curvature=self.curvature,
                eps=self.eps,
            )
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

    def multiply(self, other: Self | torch.Tensor | float) -> Self:
        # The Clifford Geometric Product: a * b = a . b + a ^ b.
        sval = self.get_scalar_value(other)
        if sval is not None:
            other = sval
        elif isinstance(other, torch.Tensor):
            other = self.__class__(
                other,
                target_dim=self.target_dim,
                curvature=self.curvature,
                eps=self.eps,
            ).storage
        else:
            other = other.storage
        return self._from_storage(self.storage * other)

    def __mul__(self, other: Self | torch.Tensor | float) -> Self:
        return self.multiply(other)

    def __rmul__(self, other: float) -> Self:
        return self.multiply(other)

    def __radd__(self, other: float) -> Self:
        return self.__add__(other)

    def __rsub__(self, other: float) -> Self:
        return -self + other

    def __rtruediv__(self, other: float) -> Self:
        return ~self * other

    def __rpow__(self, base: float | torch.Tensor) -> Self:
        if not self.is_rotor:
            raise TypeError(
                "base ** vector is not representable in CliffordHypercomplex",
            )
        sval = self.get_scalar_value(base)
        if sval is None:
            raise ValueError("Base for __rpow__ must be scalar-compatible")
        log_base = sval.log() if isinstance(sval, torch.Tensor) else math.log(sval)
        return (self * log_base).apply(torch.exp)

    def __truediv__(self, other: Self | torch.Tensor | float) -> Self:
        sval = self.get_scalar_value(other)
        if sval is not None:
            sval = sval.reciprocal() if isinstance(sval, torch.Tensor) else 1.0 / sval
            return self.multiply(sval)
        if isinstance(other, torch.Tensor):
            other = self.__class__(
                other,
                target_dim=self.target_dim,
                curvature=self.curvature,
                eps=self.eps,
            )
        return self * ~other

    def exp(self) -> Self:
        if not self.is_rotor:
            raise TypeError(
                "exp(vector) mixes grade 0 and grade 1, which is not representable in CliffordHypercomplex",
            )
        return self.apply(torch.exp)

    def log(self) -> Self:
        if not self.is_rotor:
            raise TypeError("log(vector) is only defined for rotors")
        return self.apply(torch.log)

    def dot(self, other: Self | torch.Tensor) -> torch.Tensor:
        if isinstance(other, torch.Tensor):
            other = self.__class__(
                other,
                target_dim=self.target_dim,
                curvature=self.curvature,
                eps=self.eps,
            )
        return (self.vector_tensor * other.vector_tensor).sum(dim=-1, keepdim=True)

    def wedge(self, other: Self | torch.Tensor) -> Self:
        if self.is_rotor or (isinstance(other, self.__class__) and other.is_rotor):
            raise TypeError("wedge product is only defined for vectors")
        prod = self * other
        st = prod.storage
        if not isinstance(st, CliffordRotor):
            raise RuntimeError("Internal error: Product should be a rotor!")  # noqa: TRY004
        return prod._from_storage(st._replace(scalar=torch.zeros_like(st.scalar)))

    def _matmul_reduc(self, *, prod: CliffordStorage, k_a: int) -> CliffordStorage:
        if isinstance(prod, CliffordVector):
            return prod._replace(vector=prod.vector.sum(dim=-3))
        # Binary tree reduction across K (dim=-3) for rotors
        cur = prod
        k_len = k_a
        while k_len > 1:
            half = k_len // 2
            left = _map_storage(cur, lambda t, h=half: t.narrow(-3, 0, h))
            right = _map_storage(cur, lambda t, h=half: t.narrow(-3, h, h))
            merged = left + right
            if k_len % 2 == 1:
                tail = _map_storage(cur, lambda t, s=2 * half: t.narrow(-3, s, 1))
                cur = _cat_storage(merged, tail, dim=-3)
                k_len = half + 1
            else:
                cur = merged
                k_len = half
        return _map_storage(cur, lambda t: t.squeeze(-3))

    def matmul(self, other: Self | torch.Tensor) -> Self:
        if isinstance(other, torch.Tensor):
            other = self.__class__(
                other,
                target_dim=self.target_dim,
                curvature=self.curvature,
                eps=self.eps,
            )

        a_st, b_st = self.storage, other.storage
        squeeze_m = a_st.ndim == 2
        squeeze_n = b_st.ndim == 2
        if squeeze_m:
            a_st = _map_storage(a_st, lambda t: t.unsqueeze(-3))
        if squeeze_n:
            b_st = _map_storage(b_st, lambda t: t.unsqueeze(-2))
        if a_st.ndim < 3 or b_st.ndim < 3:
            raise ValueError(
                "matmul requires at least 1 non-hypercomplex matrix dimension",
            )

        k_a = a_st.shape[-2]
        k_b = b_st.shape[-3]
        if k_a != k_b:
            errstr = f"Incompatible matrix shapes for Clifford matmul: {a_st.shape} and {b_st.shape}"
            raise ValueError(errstr)

        # Broadcast (..., M, K, 1, *) * (..., 1, K, N, *) -> (..., M, K, N, *)
        a_exp = _map_storage(a_st, lambda t: t.unsqueeze(-2))
        b_exp = _map_storage(b_st, lambda t: t.unsqueeze(-4))

        out_st = self._matmul_reduc(prod=a_exp * b_exp, k_a=k_a)

        if squeeze_m:
            out_st = _map_storage(out_st, lambda t: t.squeeze(-3))
        if squeeze_n:
            out_st = _map_storage(out_st, lambda t: t.squeeze(-2))

        res = self._from_storage(out_st)
        if res.target_dim >= out_st.ndim:
            res.target_dim = out_st.ndim - 1
        return res

    def __matmul__(self, other: Self | torch.Tensor) -> Self:
        return self.matmul(other)

    # -------------------------------------------------------------------------
    # Rotor Exponentiation & Unary Operations
    # -------------------------------------------------------------------------

    def __pow__(self, t: float | torch.Tensor | Self) -> Self:
        if isinstance(t, self.__class__):
            if (self.is_rotor, t.is_rotor) in ((True, True), (False, True)):
                return self._from_storage(self.storage**t.storage)
            raise ValueError(
                "CliffordHypercomplex exponentiation only supports scalar or rotor**rotor and vector**rotor exponents. rotor**vector and vector**vector is not allowed.",
            )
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
        st = self.storage
        if not isinstance(st, CliffordRotor):
            raise TypeError(
                "with_angle is only defined for Rotors / relative differences.",
            )

        kappa = self.storage.curvature
        if abs(kappa) <= _CURVATURE_ZERO_TOL:
            new_scalar = torch.ones_like(new_angle)
            new_beta = new_angle
        elif kappa > 0.0:
            omega = math.sqrt(kappa)
            scaled = new_angle if omega == 1.0 else new_angle * omega
            new_scalar = scaled.cosh()
            new_beta = scaled.sinh() if omega == 1.0 else scaled.sinh() / omega
        else:
            omega = math.sqrt(-kappa)
            scaled = new_angle if omega == 1.0 else new_angle * omega
            new_scalar = scaled.cos()
            new_beta = scaled.sin() if omega == 1.0 else scaled.sin() / omega

        return self._from_storage(st._replace(scalar=new_scalar, bivector_val=new_beta))

    def to_vector(self, reference: Self | None = None) -> Self:
        # Converts a Rotor/Bivector into a physical Vector perturbation.
        # If already a Vector, returns self.
        if not isinstance(self.storage, CliffordRotor):
            return self
        st = self.storage
        # If it has a defined rotation plane, the vector points along blade_v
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
