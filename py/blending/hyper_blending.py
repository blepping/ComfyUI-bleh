import math
from collections.abc import Callable
from enum import auto
from functools import partial, partialmethod
from typing import Any, Self

import torch

from ..hypercomplex import CayleyDicksonHypercomplex, CliffordHypercomplex, Hypercomplex
from ..tensor_manipulation.util import strip_components
from ..utils import Blenum, get_eps, pass_kwargs
from .base import BlendMode
from .blending import get_blend_function


class HyperBlend:
    def __init__(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        t: float | torch.Tensor,
        *,
        dim: int = 1,
        flip: bool = False,
        roll: int = 0,
        split_sign: bool | None = None,
        curvature: float = -1.0,
        dynamic_curvature: bool = False,
        anchor_a: float | torch.Tensor | str | None = None,
        anchor_b: float | torch.Tensor | str | None = None,
        anchor_a_power: float = 1.0,
        anchor_b_power: float = 1.0,
        anchor_a_abs: bool = False,
        anchor_b_abs: bool = False,
        anchor_a_scale: float = 1.0,
        anchor_b_scale: float = 1.0,
        swap_anchor: bool = False,
        # One of cayley_dickson or clifford.
        hypercomplex_mode: str = "clifford",
        eps: float | None = None,
        **kwargs: Any,
    ):
        self.eps = get_eps(ref=a, eps=eps)
        hypercomplex_mode = hypercomplex_mode.strip().lower()
        if hypercomplex_mode == "cayley_dickson":
            self.hypercomplex_class = CayleyDicksonHypercomplex
        elif hypercomplex_mode == "clifford":
            self.hypercomplex_class = CliffordHypercomplex
            anchor_a = anchor_b = None
        else:
            raise ValueError("Bad hypercomplex_mode")
        self.t = t
        self.dim = dim
        self.flip = flip
        self.roll = roll
        if split_sign is not None:
            curvature = 1.0 if split_sign else -1.0
        if dynamic_curvature:
            if abs(curvature) < 1e-06:
                raise ValueError(
                    "Can't use use dynamic curvature for insignificant base curvature",
                )
            t_mean = (
                self.t.mean().detach().cpu().item()
                if isinstance(self.t, torch.Tensor)
                else self.t
            )
            curvature = math.sin(math.pi * t_mean) * 2.0 + curvature
        self.curvature = curvature
        self.a = self.tensor_in(a)
        self.b = self.tensor_in(b)
        self.kwargs = pass_kwargs(kwargs)

        anchor_a, anchor_b = (
            e.strip().lower() if isinstance(e, str) else e for e in (anchor_a, anchor_b)
        )

        if (
            isinstance(anchor_a, str)
            and isinstance(anchor_b, str)
            and (anchor_a, anchor_b) == ("same", "same")
        ):
            raise ValueError("Can't set both anchor_s to 'same'")

        if isinstance(anchor_a, str) and anchor_a == "same":
            anchor_a = anchor_b
            same_a, same_b = True, False
        elif isinstance(anchor_b, str) and anchor_b == "same":
            anchor_b = anchor_a
            same_a, same_b = False, True
        else:
            same_a = same_b = False
        if same_a or same_b:
            anchor = self.get_anchor(
                anchor=anchor_a if same_b else anchor_b,
                for_a=same_b,
            )
            anchor_a = anchor if same_b else None
            anchor_b = None if same_b else anchor
        else:
            anchor_a = self.get_anchor(anchor=anchor_a, for_a=True)
            anchor_b = self.get_anchor(anchor=anchor_b, for_a=False)
            if (anchor_a is None) ^ (anchor_b is None):
                raise ValueError(
                    "Cannot set an anchor for only one input, must set both or neither",
                )
        if anchor_a is not None:
            if anchor_a_abs:
                anchor_a = abs(anchor_a)
            if anchor_a_power != 1:
                anchor_a = (
                    (
                        anchor_a.abs().pow_(anchor_a_power).copysign_(anchor_a)
                        if not anchor_a_abs
                        else anchor_a**anchor_a_power
                    )
                    if isinstance(anchor_a, torch.Tensor)
                    else anchor_a**anchor_a_power
                )
            if anchor_a_scale != 1:
                anchor_a = anchor_a * anchor_a_scale
        if anchor_b is not None:
            if anchor_b_abs:
                anchor_b = abs(anchor_b)
            if anchor_b_power != 1:
                anchor_b = (
                    (
                        anchor_b.abs().pow_(anchor_b_power).copysign_(anchor_b)
                        if not anchor_b_abs
                        else anchor_b**anchor_b_power
                    )
                    if isinstance(anchor_b, torch.Tensor)
                    else anchor_b**anchor_b_power
                )
            if anchor_b_scale != 1:
                anchor_b = anchor_b * anchor_b_scale
        if same_a or same_b:
            if anchor_a is None:
                anchor_a = anchor_b
            else:
                anchor_b = anchor_a
        elif swap_anchor:
            anchor_a, anchor_b = anchor_b, anchor_a
        self.anchor_a = anchor_a
        self.anchor_b = anchor_b

    def get_anchor(  # noqa: PLR0911
        self,
        *,
        anchor: float | torch.Tensor | str | None = None,
        for_a: bool,
    ) -> torch.Tensor | float | None:
        if anchor is None or isinstance(anchor, float):
            return anchor
        if isinstance(anchor, torch.Tensor):
            return anchor.to(self.a)
        if not isinstance(anchor, str):
            raise TypeError("Bad anchor type")
        if anchor == "mean":
            return (self.a if for_a else self.b).mean(dim=self.dim, keepdim=True)
        if anchor == "meanother":
            return (self.b if for_a else self.a).mean(dim=self.dim, keepdim=True)
        if anchor in {"globalmean", "meandiff"}:
            ma = self.a.mean(dim=self.dim, keepdim=True)
            mb = self.b.mean(dim=self.dim, keepdim=True)
            if anchor == "globalmean":
                return ma.lerp(mb, 0.5)
            if for_a:
                return ma - mb
            return mb - ma
        raise ValueError("Bad anchor mode")

    def tensor_in(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.roll:
            tensor = tensor.roll(self.roll, self.dim)
        if self.flip:
            tensor = tensor.flip(self.dim)
        return tensor

    def tensor_out(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.flip:
            tensor = tensor.flip(self.dim)
        if self.roll:
            tensor = tensor.roll(self.roll * -1, self.dim)
        return tensor

    def to_hyper(
        self,
        tensor: torch.Tensor,
        *,
        anchor: float | torch.Tensor | None = None,
    ) -> Hypercomplex:
        result = self.hypercomplex_class(
            tensor,
            target_dim=self.dim,
            curvature=self.curvature,
            eps=self.eps,
        )
        return (
            result
            if anchor is None or not hasattr(result, "embed")
            else result.embed(target_dim=self.dim, real_anchor=anchor)
        )

    def __call__(self) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def blend(cls, *args: Any, **kwargs: Any) -> torch.Tensor:
        return cls(*args, **kwargs)()


class HyperSLERP(HyperBlend):
    def __call__(self) -> torch.Tensor:
        a = self.to_hyper(self.a, anchor=self.anchor_a)
        b = self.to_hyper(self.b, anchor=self.anchor_b)
        if isinstance(self.t, torch.Tensor):
            t = self.t.mean().detach().cpu().item()
        else:
            t = self.t
        return self.tensor_out(a.slerp(b, t).extract())


hyper_slerp = HyperSLERP.blend


class HyperPolarSLERP(HyperBlend):
    def __init__(self, *args: Any, max_angle_deg: float = 85.0, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.max_angle_deg = max_angle_deg

    def __call__(self) -> torch.Tensor:
        a = self.to_hyper(self.a, anchor=self.anchor_a)
        b = self.to_hyper(self.b, anchor=self.anchor_b)
        if isinstance(self.t, torch.Tensor):
            t = self.t.mean().detach().cpu().item()
        else:
            t = self.t
        guided_norm = a.norm().lerp_(b.norm(), t).clamp_min_(self.eps)
        diff_rotor = ~a * b
        current_angle = diff_rotor.angle()
        max_rad = (self.max_angle_deg / 180.0) * torch.pi
        target_angle = current_angle * t
        guided_angle = (target_angle / max_rad).tanh_().mul_(max_rad)
        guided_diff = diff_rotor.with_angle(guided_angle)
        rotated = a * guided_diff
        unit_rotated = rotated / rotated.norm()
        result = (unit_rotated * guided_norm).extract()
        return self.tensor_out(result)


hyper_polar_slerp = HyperPolarSLERP.blend


class TwistMode(Blenum):
    CURL = auto()
    REFLECTION = auto()
    REFLECTION_INVERSE = auto()
    DOUBLE_ROTATION = auto()
    NULLSPACE = auto()
    CURVATURE = auto()
    BOOST = auto()
    ASSOCIATOR = auto()
    WILSON_LOOP = auto()
    ROTOR_COMMUTATOR = auto()
    ROTOR_ADJOINT = auto()
    CURL_REFLECTED_NULLSPACE = auto()
    CURL_REFLECTED_DOUBLE_ROTATION = auto()
    CURL_BOOSTED_NULLSPACE = auto()
    CURL_BOOSTED_DOUBLE_ROTATION = auto()
    CURL_REFLECTED_REFLECTION_INVERSE = auto()
    CASCADE_GYRO = auto()
    CASCADE_WARP = auto()
    CASCADE_DEEP_NULLSPACE = auto()
    SPACETIME_GYROSCOPE = auto()
    RELATIVISTIC_THOMAS_PRECESSION = auto()


class TwistInputNormMode(Blenum):
    RAW = auto()
    NORM = auto()


class TwistOutputNormMode(Blenum):
    RAW = auto()
    DIFFNORM = auto()
    STD = auto()


class HyperGeometricBlend(HyperBlend):
    def __init__(
        self,
        *args: Any,
        blend_mode: str | Callable = torch.lerp,
        twist_mode: str = "curl",
        twist_blend_mode: str | Callable | None = None,
        twist_blend_scale: float | None = 2.0,
        twist_diff_scale: float | None = None,
        twist_scale: float = 0.5,
        twist_diff_base_a: bool = True,
        twist_reference: torch.Tensor | None = None,
        # One of: raw, norm, normab, normba
        twist_input_norm_mode: str = "raw",
        twist_output_norm_mode: str = "diffnorm",
        # This applies to the top-level inputs.
        twist_input_center_strength: float = 0.0,
        # This applies to the final output.
        twist_output_center_strength: float = 0.0,
        twist_normalize_higher_order: bool = True,
        twist_center_higher_order_input_strength: float = 0.0,
        twist_center_higher_order_output_strength: float = 0.0,
        second_angle_scale: float = 1.0,
        return_twist: bool = False,
        **kwargs: Any,
    ):
        tm = TwistMode.build(twist_mode)
        th = getattr(self, f"twist_{tm.name.lower()}", None)
        if th is None:
            known_modes = ", ".join(ttype.name for ttype in TwistMode)
            errstr = f"Unhandled twist mode. Known modes: {known_modes}"
            raise RuntimeError(errstr)
        bf = get_blend_function(blend_mode)
        tbf = get_blend_function(twist_blend_mode)
        super().__init__(*args, **kwargs)
        self.twist_mode = tm
        self.twist_input_norm_mode = TwistInputNormMode.build(twist_input_norm_mode)
        self.twist_output_norm_mode = TwistOutputNormMode.build(twist_output_norm_mode)
        self.twist_input_center_strength = twist_input_center_strength
        self.twist_output_center_strength = twist_output_center_strength
        self.twist_center_higher_order_input_strength = (
            twist_center_higher_order_input_strength
        )
        self.twist_center_higher_order_output_strength = (
            twist_center_higher_order_output_strength
        )
        self.twist_normalize_higher_order = twist_normalize_higher_order
        self.twist_handler = th
        self.blend_function = partial(bf, **self.kwargs)
        self.twist_blend_function = None if tbf is None else partial(tbf, **self.kwargs)
        self.twist_blend_scale = twist_blend_scale
        self.twist_diff_scale = twist_diff_scale
        self.twist_scale = twist_scale
        self.twist_diff_base_a = twist_diff_base_a
        self.twist_reference = (
            None if twist_reference is None else self.tensor_in(twist_reference)
        )
        self.second_angle_scale = second_angle_scale
        self.return_twist = return_twist

    def norm_hypers(self, *args: Hypercomplex) -> tuple[Hypercomplex, ...]:
        return tuple(h.unit() for h in args)

    def _twist_reference(self, ha: Hypercomplex, hb: Hypercomplex) -> Hypercomplex:  # noqa: ARG002
        if self.twist_reference is not None:
            ref = self.twist_reference.movedim(self.dim, -1)
        else:
            ref = ha.vector_tensor.roll(1, -1)
        return ha.promote(ref, move_dim=False)

    def _twist_curvature_sign(
        self,
        ha: Hypercomplex,
        hb: Hypercomplex,
        *,
        op: Callable[[Self, Hypercomplex, Hypercomplex], Hypercomplex],
        sign: int | None = None,
        # Overrides sign if provided.
        curvature: float | None = None,
        **kwargs: Any,
    ) -> Hypercomplex:
        orig_a = ha.curvature
        orig_b = hb.curvature
        if curvature is not None:
            target_k = curvature
        elif sign is not None:
            mag = abs(orig_a)
            target_k = (1.0 if mag <= 1e-8 else mag) * sign
        else:
            target_k = orig_a
        if orig_a == target_k and orig_b == target_k:
            return op(self, ha, hb, **kwargs)
        try:
            ha.curvature = target_k
            hb.curvature = target_k
            result = op(self, ha, hb, **kwargs)
            result.curvature = orig_a
            return result
        finally:
            ha.curvature = orig_a
            hb.curvature = orig_b

    def _twist_higher_order(
        self,
        ha: Hypercomplex,
        hb: Hypercomplex,
        *,
        op1: Callable[[Self, Hypercomplex, Hypercomplex], Hypercomplex],
        op2: Callable[[Self, Hypercomplex, Hypercomplex], Hypercomplex],
        op3: Callable[[Self, Hypercomplex, Hypercomplex], Hypercomplex],
    ) -> Hypercomplex:
        t1, t2 = ha, hb
        if self.twist_center_higher_order_input_strength != 0:
            t1 = t1.centered(strength=self.twist_center_higher_order_input_strength)
            t2 = t2.centered(strength=self.twist_center_higher_order_input_strength)
        if self.twist_normalize_higher_order:
            t1, t2 = self.norm_hypers(op1(self, t1, t2), op2(self, t1, t2))
        return op3(self, t1, t2).centered(
            strength=self.twist_center_higher_order_output_strength,
        )

    def twist_curl(self, ha: Hypercomplex, hb: Hypercomplex) -> Hypercomplex:
        return ha * hb - hb * ha

    def twist_double_rotation(self, ha: Hypercomplex, hb: Hypercomplex) -> Hypercomplex:
        # Double Rotation: Simultaneously rotates in Plane 1 = span(u, v)
        # AND in the completely orthogonal 2D complement plane Plane 2 = span(p, q)
        u_base = ha.vector_tensor / torch.linalg.norm(
            ha.vector_tensor,
            dim=-1,
            keepdim=True,
        ).clamp_min_(self.eps)
        v_perp = strip_components(hb.vector_tensor, u_base, dim=-1)
        v_perp_norm = torch.linalg.norm(
            v_perp,
            dim=-1,
            keepdim=True,
        ).clamp_min_(self.eps)
        v_base = v_perp / v_perp_norm

        # Build orthonormal basis (p, q) in the orthogonal complement space
        r1 = self._twist_reference(ha, hb).vector_tensor
        p = strip_components(r1, u_base, v_base, dim=-1)
        p = p.div_(torch.linalg.norm(p, dim=-1, keepdim=True).clamp_min_(self.eps))

        r2 = r1.roll(1, dims=-1)
        q = strip_components(r2, u_base, v_base, p, dim=-1)
        q = q.div_(torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min_(self.eps))

        # Primary angle between a and b
        rel_rotor = ~ha * hb
        theta_1 = rel_rotor.angle()
        theta_2 = theta_1 * self.second_angle_scale

        # Energy to spin into the second plane
        # Gyroscopic displacement in the orthogonal complement plane
        disp_p = v_perp_norm * (theta_2.cos().sub_(1.0)) * p
        disp_q = v_perp_norm * theta_2.sin_() * q
        twist_vec = disp_p.add_(disp_q)
        return ha.promote(twist_vec, move_dim=False)

    def twist_reflection(self, ha: Hypercomplex, hb: Hypercomplex) -> Hypercomplex:
        return hb * ha * hb**-1.0

    def twist_reflection_inverse(
        self,
        ha: Hypercomplex,
        hb: Hypercomplex,
    ) -> Hypercomplex:
        return ha * hb * ha**-1.0

    def twist_nullspace(self, ha: Hypercomplex, hb: Hypercomplex) -> Hypercomplex:
        # 3-Blade Nullspace Push: Finds the unique vector direction perpendicular
        # to BOTH a and b spanned by a 3rd reference vector c
        u_base = ha.vector_tensor / ha.vector_tensor.norm(
            dim=-1,
            keepdim=True,
        ).clamp_min_(self.eps)
        v_perp = strip_components(hb.vector_tensor, u_base, dim=-1)
        v_base = v_perp / v_perp.norm(dim=-1, keepdim=True).clamp_min_(self.eps)

        c = self._twist_reference(ha, hb).vector_tensor
        if self.twist_reference is None:
            c += hb.vector_tensor.roll(-1, -1)

        # Double Gram-Schmidt: strip components along a and b
        c_perp = strip_components(c, u_base, v_base, dim=-1)
        c_norm = c_perp.norm(dim=-1, keepdim=True).clamp_min_(self.eps)
        w_dir = c_perp.div_(c_norm)

        # Scale by the area of the a ^ b bivector to couple with angular divergence
        rel_rotor = ~ha * hb
        sin_theta = rel_rotor.angle().sin_().abs_()
        twist_vec = w_dir * v_perp.norm(dim=-1, keepdim=True).mul_(sin_theta)
        return ha.promote(twist_vec, move_dim=False)

    def twist_curvature(self, ha: Hypercomplex, hb: Hypercomplex) -> Hypercomplex:
        # Curvature Holonomy Loop: R_2^-1 * R_1^-1 * R_2 * R_1
        # Traces a closed loop across non-commuting rotation planes
        r1_rotor = ~ha * hb
        r1_rotor = r1_rotor.with_angle(r1_rotor.angle() * self.twist_scale)

        hc = self._twist_reference(ha, hb)

        r2_rotor = ~ha * hc
        r2_rotor = r2_rotor.with_angle(r2_rotor.angle() * self.twist_scale)

        # Apply sequential path to vector a: R1 -> R2 -> R1^-1 -> R2^-1
        v_loop = ha * r1_rotor
        v_loop = v_loop * r2_rotor
        v_loop = v_loop * ~r1_rotor
        v_loop = v_loop * ~r2_rotor

        # Curvature displacement
        twist_vec = v_loop.vector_tensor - ha.vector_tensor
        return ha.promote(twist_vec, move_dim=False)

    def _twist_boost(self, ha: Hypercomplex, hb: Hypercomplex) -> Hypercomplex:
        # Relativistic Boost: hyperbolic acceleration along geodesics
        diff = ~ha * hb
        t = self.t
        t_scalar = (
            t if not isinstance(t, torch.Tensor) else t.mean().detach().cpu().item()
        )
        boosted = ha * (diff**t_scalar)
        twist_vec = boosted.vector_tensor.sub_(ha.vector_tensor)
        return ha.promote(twist_vec, move_dim=False)

    twist_boost = partialmethod(_twist_curvature_sign, op=_twist_boost, sign=1)

    def twist_associator(self, ha: Hypercomplex, hb: Hypercomplex) -> Hypercomplex:
        if not isinstance(ha, CayleyDicksonHypercomplex) or self.a.shape[self.dim] < 8:
            raise ValueError(
                "Associator mode only supports Cayley-Dickson hypercomplex mode and the number dimension must be at least 8.",
            )
        hc = (
            ha.promote(self.twist_reference.to(self.a))
            if self.twist_reference is not None
            else (hb - ha if self.twist_diff_base_a else ha - hb)
        )
        return ((ha * hb) * hc) - (ha * (hb * hc))

    def twist_wilson_loop(self, ha: Hypercomplex, hb: Hypercomplex) -> Hypercomplex:
        # Reference vector c (or rolled fallback)
        hc = self._twist_reference(ha, hb)

        # 3 cyclic relative rotors: a -> b -> c -> a
        r_ab = ~ha * hb
        r_bc = ~hb * hc
        r_ca = ~hc * ha

        # Rotor * Rotor * Rotor composition (uses _multiply_rrr twice!)
        r_loop = (r_ab * r_bc) * r_ca

        # Scale loop angle by twist_scale
        scaled_loop = r_loop.with_angle(r_loop.angle() * self.twist_scale)

        # Holonomy displacement on vector a
        v_transported = ha * scaled_loop
        return v_transported - ha

    def twist_rotor_commutator(
        self,
        ha: Hypercomplex,
        hb: Hypercomplex,
    ) -> Hypercomplex:
        # Two input rotations in different planes:
        r1 = ~ha * hb  # plane span(a, b)

        hc = self._twist_reference(ha, hb)
        r2 = ~ha * hc  # plane span(a, c)

        # Lie bracket on Spin(D): R1 * R2 - R2 * R1
        # Uses _multiply_rrr twice!
        return (r1 * r2) - (r2 * r1)

    def twist_rotor_adjoint(self, ha: Hypercomplex, hb: Hypercomplex) -> Hypercomplex:
        # Primary geodesic rotor from a to b
        r1 = ~ha * hb

        # Secondary rotation against reference
        hc = self._twist_reference(ha, hb)
        r2 = ~ha * hc

        # Transport the plane of R2 along the geodesic R1: R1 * R2 * R1^-1
        r_transported = (r1 * r2) * ~r1

        # Apply the transported rotation to vector a
        v_adj = ha * r_transported
        return v_adj - ha

    twist_curl_reflected_nullspace = partialmethod(
        _twist_higher_order,
        op1=twist_reflection,
        op2=twist_nullspace,
        op3=twist_curl,
    )

    twist_curl_reflected_double_rotation = partialmethod(
        _twist_higher_order,
        op1=twist_reflection,
        op2=twist_double_rotation,
        op3=twist_curl,
    )

    twist_curl_boosted_nullspace = partialmethod(
        _twist_higher_order,
        op1=twist_boost,
        op2=twist_nullspace,
        op3=twist_curl,
    )

    twist_curl_boosted_double_rotation = partialmethod(
        _twist_higher_order,
        op1=twist_boost,
        op2=twist_double_rotation,
        op3=twist_curl,
    )

    twist_curl_reflected_reflection_inverse = partialmethod(
        _twist_higher_order,
        op1=twist_reflection,
        op2=twist_reflection_inverse,
        op3=twist_curl,
    )

    twist_cascade_gyro = partialmethod(
        _twist_higher_order,
        op1=twist_reflection,
        op2=twist_nullspace,
        op3=twist_double_rotation,
    )

    twist_cascade_warp = partialmethod(
        _twist_higher_order,
        op1=twist_reflection,
        op2=twist_nullspace,
        op3=twist_boost,
    )

    twist_cascade_deep_nullspace = partialmethod(
        _twist_higher_order,
        op1=twist_reflection,
        op2=twist_nullspace,
        op3=twist_nullspace,
    )

    twist_spacetime_gyroscope = partialmethod(
        _twist_higher_order,
        op1=partial(_twist_curvature_sign, op=twist_reflection, sign=1),
        op2=twist_nullspace,
        op3=twist_double_rotation,
    )

    twist_relativistic_thomas_precession = partialmethod(
        _twist_higher_order,
        op1=partial(_twist_curvature_sign, op=twist_curvature, sign=1),
        op2=partial(_twist_curvature_sign, op=twist_nullspace, sign=-1),
        op3=twist_curl,
    )

    def __call__(self) -> torch.Tensor:
        bf = self.blend_function
        tbf = self.twist_blend_function
        a, b, t = self.a, self.b, self.t
        linear_blend = bf(self.a, self.b, self.t)
        if self.twist_scale == 0:
            return linear_blend
        base = a if self.twist_diff_base_a else b

        if tbf is None:
            linear_diff = b - base if self.twist_diff_base_a else a - base
        else:
            twist_t = t if self.twist_blend_scale is None else self.twist_blend_scale
            linear_diff = tbf(a, b, twist_t) - base

        if self.twist_diff_scale not in (None, 1.0):
            linear_diff = linear_diff * self.twist_diff_scale

        hyper_a = self.to_hyper(b - linear_diff)
        hyper_b = self.to_hyper(a + linear_diff)
        linear_diff_internal = linear_diff.movedim(self.dim, -1)
        inormmode = self.twist_input_norm_mode
        ti1, ti2 = hyper_a, hyper_b
        input_centering = self.twist_input_center_strength
        if input_centering != 0:
            ti1 = ti1.centered(strength=input_centering)
            ti2 = ti2.centered(strength=input_centering)
        if inormmode == TwistInputNormMode.NORM:
            ti1 = ti1 / ti1.norm()
            ti2 = ti2 / ti2.norm()
        twist_vector = self.twist_handler(ti1, ti2).to_vector()

        twist_scale = self.twist_scale
        onormmode = self.twist_output_norm_mode
        if onormmode == TwistOutputNormMode.DIFFNORM:
            tbase_norm = twist_vector.norm()
            ld_norm_scaled = (
                hyper_a.promote(linear_diff_internal, move_dim=False)
                .norm()
                .mul_(twist_scale)
            )
            normalized_twist = twist_vector / tbase_norm
            scaled_twist = (normalized_twist * ld_norm_scaled).extract()
        else:
            scaled_twist = twist_vector.extract()
            if onormmode == TwistOutputNormMode.STD:
                twist_std = scaled_twist.std(
                    dim=self.dim,
                    keepdim=True,
                ).clamp_min_(self.eps)
                if twist_scale != 1.0:
                    twist_std /= twist_scale
                scaled_twist *= twist_std
            elif twist_scale != 1.0:
                scaled_twist *= twist_scale
        output_centering = self.twist_output_center_strength
        if output_centering != 0:
            twist_mean = scaled_twist.mean(dim=self.dim, keepdim=True)
            if output_centering != 1:
                twist_mean *= output_centering
            scaled_twist -= twist_mean
        return self.tensor_out(
            scaled_twist if self.return_twist else linear_blend.add_(scaled_twist),
        )


hyper_geometric_blend = HyperGeometricBlend.blend


BLEND_FUNCTIONS = {
    "hyper_slerp": BlendMode(hyper_slerp),
    "hyper_polar_slerp": BlendMode(hyper_polar_slerp),
    "hyper_geometric_blend": BlendMode(hyper_geometric_blend),
}
