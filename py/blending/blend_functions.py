import math
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import kornia.filters as kf
import torch
import torch.nn.functional as nnf
from tqdm import tqdm

from ..tensor_manipulation.util import ortho_projection, soft_clamp
from ..utils import get_eps, pass_kwargs
from .base import BlendMode
from .blending import BLENDING_MODES, get_blend_function


def altslerp(
    v0: torch.Tensor,
    v1: torch.Tensor,
    t: float | torch.Tensor,
    *,
    dot_threshold: float = 0.9995,
    # Angle limits in degrees. None = unbounded.
    angle_limit_a: float | None = None,  # Limit when t < 0 (past v0)
    angle_limit_b: float | None = None,  # Limit when t > 0 (towards/past v1)
    # If True, scales the [0, 1] range into the limit (Soft Anchor).
    # If False, hard-clamps the angle (CFG safety cap).
    scale_angle: bool = False,
    coeff_a_min: float | None = None,
    coeff_a_max: float | None = None,
    coeff_b_min: float | None = None,
    coeff_b_max: float | None = None,
    # Defaults to -2 for 4D tensors, otherwise -1.
    start_dim: int | None = None,
    end_dim: int = -1,
    blend_mode: str | Callable = torch.lerp,
    # When enabled, the directions get SLERPed but the magnitudes
    # use the fallback blend.
    alt_mode: int = 0,
    # Not recommended.
    shortest_path: bool = False,
    # Pearson correlation rather than cosine similar as normal SLERP.
    centered: bool = False,
    only_center_sim: bool = False,
    stiffness: float = 0.0,
    eps: float | None = None,
    **kwargs: Any,
):
    if isinstance(blend_mode, str):
        blend_mode = BLENDING_MODES[blend_mode]
    kwargs = pass_kwargs(kwargs)
    eps = get_eps(ref=v0, eps=eps)

    if start_dim is None:
        start_dim = v0.ndim - (2 if v0.ndim > 3 else 1)
    else:
        start_dim = start_dim if start_dim >= 0 else v0.ndim + start_dim
    end_dim = end_dim if end_dim >= 0 else v0.ndim + end_dim

    orig_shape = v0.shape

    v0 = v0.flatten(start_dim=start_dim, end_dim=end_dim).movedim(start_dim, -1)
    v1 = v1.flatten(start_dim=start_dim, end_dim=end_dim).movedim(start_dim, -1)
    v0_orig, v1_orig = v0, v1

    if isinstance(t, torch.Tensor):
        t_short_dims = start_dim + 1 - t.ndim
        t = (
            t.reshape(*t.shape, *(1,) * t_short_dims)
            if t_short_dims > 0
            else t.flatten(start_dim=start_dim, end_dim=end_dim).movedim(start_dim, -1)
        )

    if centered:
        v0_mean = v0.mean(dim=-1, keepdim=True)
        v1_mean = v1.mean(dim=-1, keepdim=True)
        # blended_mean = torch.lerp(v0_mean, v1_mean, t)
        v0 = v0 - v0_mean
        v1 = v1 - v1_mean
        # del v0_mean, v1_mean
    else:
        v0_mean = v1_mean = None

    v0_norm = torch.linalg.norm(v0, dim=-1, keepdim=True)
    v1_norm = torch.linalg.norm(v1, dim=-1, keepdim=True)

    is_zero = v0_norm < eps
    is_zero |= v1_norm < eps

    v0_normed = v0 / v0_norm.clamp_min_(eps)
    v1_normed = v1 / v1_norm.clamp_min_(eps)

    # Cosine similarity
    dot = v0_normed.mul_(v1_normed).sum(dim=-1, keepdim=True)
    dot_mag = dot.abs()
    dot = dot.clamp_(-1.0 + eps, 1.0 - eps)
    if shortest_path:
        dot_sign = dot.sign()
        dot_sign.masked_fill_(dot_sign == 0, 1.0)
        theta_0 = dot.abs_().acos_()
    else:
        dot_sign = None
        theta_0 = dot.acos_()

    gotta_lerp = dot_mag > dot_threshold
    gotta_lerp |= is_zero

    num_vectors = gotta_lerp.numel()
    lerp_count = gotta_lerp.sum().item()
    # tqdm.write(f"ALTSLERP: lerp pct={lerp_count / num_vectors:.4f}")

    any_lerp = lerp_count > 0
    any_slerp = lerp_count < num_vectors

    if not any_slerp:
        return (
            blend_mode(v0_orig, v1_orig, t, **kwargs)
            .movedim(-1, start_dim)
            .reshape(orig_shape)
        )

    if only_center_sim and centered:
        centered = False
        v0_mean = v1_mean = None
        v0, v1 = v0_orig, v1_orig

    # --- Angle Bounding Logic ---
    lim_a_rad = None if angle_limit_a is None else -math.radians(angle_limit_a)
    lim_b_rad = None if angle_limit_b is None else math.radians(angle_limit_b)

    if scale_angle and lim_b_rad is not None:
        # theta_t = theta_0.clamp_max(lim_b_rad) * t
        theta_t = (
            soft_clamp(theta_0, min_val=None, max_val=lim_b_rad, stiffness=stiffness)
            * t
        )
    else:
        theta_t = theta_0 * t

    if lim_b_rad is not None or lim_a_rad is not None:
        theta_t = soft_clamp(theta_t, lim_a_rad, lim_b_rad, stiffness=stiffness)
        # theta_t = theta_t.clamp_(min=lim_a_rad, max=lim_b_rad)

    sin_theta_0 = theta_0.sin()
    sin_theta_t = theta_t.sin()

    s0 = (theta_0 - theta_t).sin_().div_(sin_theta_0)
    s1 = sin_theta_t.div_(sin_theta_0)
    # tqdm.write(
    #     f"SLERP: alpha={t}, s0={s0}, s1={s1}".replace("\n", " ").replace("  ", " ")
    # )
    if dot_sign is not None:
        s1 *= dot_sign
    if coeff_a_min is not None or coeff_a_max is not None:
        s0 = s0.clamp_(min=coeff_a_min, max=coeff_a_max)
    if coeff_b_min is not None or coeff_b_max is not None:
        s1 = s1.clamp_(min=coeff_b_min, max=coeff_b_max)

    out = blend_mode(v0, v1, t, **kwargs) if any_lerp else None
    if alt_mode in {1, 2}:
        slerped = (v0_normed * s0).add_(v1_normed * s1)
        slerped *= (
            blend_mode(v0_norm, v1_norm, t, **kwargs)
            if alt_mode == 1
            else blend_mode(v0.abs(), v1.abs(), t, **kwargs)
        )
    elif centered:
        slerped = v0.mul_(s0).add_(v1.mul_(s1))
    else:
        slerped = (v0 * s0).add_(v1 * s1)

    out = slerped if out is None else torch.where(gotta_lerp, out, slerped)
    if v0_mean is not None:
        out += v0_mean.mul_(s0)
    if v1_mean is not None:
        out += v1_mean.mul_(s1)
    return out.movedim(-1, start_dim).reshape(orig_shape)


def stochasistic_blend(
    a,
    b,
    t,
    *,
    cpu=False,
    fuzz=0.1,
    clamp_t: bool | tuple = True,
    blend=torch.lerp,
    **kwargs: Any,
):
    if not isinstance(t, torch.Tensor):
        t = torch.tensor((t,), dtype=a.dtype, device=a.device)
    t_orig = t
    t = t.broadcast_to(a.shape)
    tadj = torch.rand(
        *t.shape,
        dtype=a.dtype,
        layout=a.layout,
        device="cpu" if cpu else a.device,
    )
    if tadj.device != a.device:
        tadj = tadj.to(a.device)
    tadj = tadj.mul_(fuzz * 2).sub_(fuzz)
    tadj += t
    if isinstance(clamp_t, tuple):
        tadj = tadj.clamp_(*clamp_t)
    elif clamp_t:
        tmin, tmax = t_orig.aminmax()
        tadj = tadj.clamp_(min(0, tmin), max(1.0, tmax))
    return blend(a, b, tadj, **pass_kwargs(kwargs))


def gaussian_smoothing(
    t: torch.Tensor,
    kernel_size,
    sigma: float | tuple | list,
) -> torch.Tensor:
    if not isinstance(kernel_size, (list, tuple)):
        kernel_size = (kernel_size,)
    if not isinstance(sigma, (list, tuple)):
        sigma = (sigma,)
    ndim = t.ndim
    ts = t.shape
    if ndim == 1:
        gk = kf.kernels.gaussian(
            kernel_size[0],
            torch.tensor(sigma, dtype=t.dtype, device=t.device),
            device=t.device,
            dtype=t.dtype,
        )[None, None, ...]
        return nnf.conv2d(
            t[None, None, None, ...],
            gk,
            padding=(0, gk.numel() // 2),
        ).view(t.numel())
    if ndim == 2:
        t = t[None, None, ...]
    elif ndim == 3:
        t = t[None, ...]
    elif ndim == 5:
        t = t.reshape(ts[0], ts[1] * ts[2], *ts[3:])
    elif ndim != 4:
        raise ValueError("Can't handle tensor shape")
    if len(kernel_size) == 1:
        kernel_size = kernel_size * 2
    if len(sigma) == 1:
        sigma = sigma * 2
    result = kf.gaussian_blur2d(t, kernel_size, sigma)
    if ndim == 5:
        return result.reshape(*ts)
    while result.ndim > ndim and result.shape[0] == 1:
        result = result.squeeze(0)
    return result


class ProbBlend:
    @staticmethod
    def output(a: torch.Tensor, b: torch.Tensor, b_t: torch.Tensor) -> torch.Tensor:
        return torch.where(b_t.to(device=a.device, dtype=torch.bool), b, a)

    def __call__(
        self,
        a,
        b,
        t,
        *,
        cpu=False,
        collapse_dims=(),
        **kwargs: Any,
    ):
        t_device = torch.device("cpu") if cpu else a.device
        if not isinstance(t, torch.Tensor):
            t = torch.tensor((t,), dtype=a.dtype, device=t_device)
        elif t.device != t_device:
            t = t.detach().clone().to(t_device)
        tmin, tmax = t.aminmax()
        tmin, tmax = min(tmin, 0.0), max(tmax, 1.0)
        t = t - tmin
        tdiv = tmax - tmin
        if tdiv != 0:
            t /= tdiv
        if collapse_dims:
            dims = a.ndim
            prob_shape = list(a.shape)
            for didx in collapse_dims:
                if didx >= dims:
                    continue
                prob_shape[didx] = 1
        else:
            prob_shape = a.shape
        t = torch.bernoulli(t.clamp_(0, 1).broadcast_to(prob_shape)).to(a)
        return self.output(a, b, t, **pass_kwargs(kwargs))


class ProbBlendSmoothed(ProbBlend):
    @staticmethod
    def output(
        a: torch.Tensor,
        b: torch.Tensor,
        b_t: torch.Tensor,
        *,
        output_blend=torch.lerp,
        kernel_size: int | tuple | list = 3,
        sigma: float | tuple | list = 1.0,
    ) -> torch.Tensor:
        t = b_t.to(device=a.device, dtype=a.dtype)
        t = gaussian_smoothing(t, kernel_size, sigma)
        return output_blend(a, b, t)


prob_blend = ProbBlend()
prob_blend_smoothed = ProbBlendSmoothed()


# Originally referenced from https://github.com/54rt1n/ComfyUI-DareMerge
# Doesn't handle non-scalar t very well.
def gradient_blend_(
    a: torch.Tensor,
    b: torch.Tensor,
    t: float | torch.Tensor,
    *,
    dim: int = -1,
    scaling_constant: float = 0.9,
    blend_function: Callable = torch.lerp,
    **kwargs: Any,
) -> torch.Tensor:
    dim = max(0, min(a.ndim - 1, a.ndim + dim if dim < 0 else dim))
    if not isinstance(t, torch.Tensor):
        t = a.new_full((1,), t)
    if t.ndim > 0 and t.numel() > 1:
        t = t.broadcast_to(a.shape).mean(dim=dim, keepdim=True)
    count = a.shape[dim]
    peak_idx = int(count * (1 - t))
    ratios = a.new_zeros(count)
    torch.arange(peak_idx, out=ratios[:peak_idx]).div_(peak_idx)
    torch.arange(count - peak_idx - 1, -1, -1, out=ratios[peak_idx:]).div_(
        count - peak_idx,
    )
    if scaling_constant != 1:
        ratios *= scaling_constant
    ratios = ratios.view(tuple(1 if i != dim else -1 for i in range(a.ndim)))
    return blend_function(a, b, ratios, **pass_kwargs(kwargs))


def gradient_blend(
    a: torch.Tensor,
    b: torch.Tensor,
    t: float | torch.Tensor,
    *,
    flatten_start_dim: int = 1,
    scaling_constant: float = 0.9,
    blend_function: Callable = torch.lerp,
    **kwargs: Any,
) -> torch.Tensor:
    shape = a.shape
    # print("\nBLEND:", t)
    if isinstance(t, torch.Tensor) and t.ndim > 0 and t.numel() > 1:
        t = t.mean()
    if a.ndim > 2:
        a = a.flatten(start_dim=flatten_start_dim)
        b = b.flatten(start_dim=flatten_start_dim)
    count = a.shape[-1]
    peak_idx = int(count * (1 - t))
    ratios = a.new_zeros(count)
    torch.arange(peak_idx, out=ratios[:peak_idx]).div_(peak_idx)
    torch.arange(count - peak_idx - 1, -1, -1, out=ratios[peak_idx:]).div_(
        count - peak_idx,
    )
    if scaling_constant != 1:
        ratios *= scaling_constant
    result = blend_function(a, b, ratios, **pass_kwargs(kwargs))
    if result.shape != shape:
        return result.reshape(*shape).contiguous()
    return result


def slice_blend(
    a: torch.Tensor,
    b: torch.Tensor,
    t: float | torch.Tensor,
    *,
    flatten: bool = True,
    dim: int = 1,
    flip_a: bool = False,
    flip_b: bool = False,
    flip_out: bool = False,
) -> torch.Tensor:
    if isinstance(t, torch.Tensor):
        t = t.mean().clamp(0, 1)
    else:
        t = a.new_full((1,), t).clamp(0, 1)
    if t == 0:
        return a
    if t == 1:
        return b
    orig_shape = a.shape
    if a.ndim > 2 and flatten:
        a = a.flatten(start_dim=dim)
        b = b.flatten(start_dim=dim)
    elsb = int(a.shape[dim] * t)
    elsa = a.shape[dim] - elsb
    astart, aend = (None, elsa) if not flip_a else (a.shape[dim] - elsa, None)
    bstart, bend = (None, elsb) if flip_b else (a.shape[dim] - elsb, None)
    aslice = tuple(
        slice(None) if i != dim else slice(astart, aend) for i in range(a.ndim)
    )
    bslice = tuple(
        slice(None) if i != dim else slice(bstart, bend) for i in range(a.ndim)
    )
    achunk, bchunk = a[aslice], b[bslice]
    result = torch.cat((bchunk, achunk) if flip_out else (achunk, bchunk), dim=dim)
    return result.reshape(orig_shape)


def slice_blend_smooth(
    a: torch.Tensor,
    b: torch.Tensor,
    t: float | torch.Tensor,
    *,
    flatten: bool = True,
    dim: int = 1,
    fade_percent_l: float = 0.1,
    fade_percent_r: float = 0.1,
    always_fade: bool = False,
    b_start_percent: float = 1.0,
    b_blend_max: float = 1.0,
    invert: bool = False,  # Doesn't work propertly at the moment.
    blend_function: Callable = torch.lerp,
    **kwargs: Any,
) -> torch.Tensor:
    if isinstance(t, torch.Tensor):
        t = t.mean().clamp(0, 1)
    else:
        t = a.new_full((1,), t).clamp_(0, 1)
    if invert:
        t = 1 - t
        b, a = a, b
    if t == 0:
        return a
    b_start_percent = max(0.0, min(1.0, b_start_percent))
    fade_percent_l = (
        max(0.0, min(1.0, fade_percent_l))
        if b_start_percent > 0 and not always_fade
        else 0.0
    )
    fade_percent_r = (
        max(0.0, min(1.0, fade_percent_r))
        if b_start_percent < 1 and not always_fade
        else 0.0
    )
    fade_mul = 1.0 / max(1.0, fade_percent_l + fade_percent_r)
    orig_shape = a.shape
    if flatten and dim < a.ndim - 1:
        a = a.flatten(start_dim=dim)
        b = b.flatten(start_dim=dim)
    dim_els = a.shape[dim]
    els_b = int(dim_els * t)
    if invert:
        els_b += int((dim_els - els_b) * (fade_percent_l + fade_percent_r) * fade_mul)

    els_a = dim_els - els_b
    b_start = int(els_a * b_start_percent)
    b_end = b_start + els_b
    elslfade, elsrfade = (
        int(els_b * fade_percent_l * fade_mul),
        int(els_b * fade_percent_r * fade_mul),
    )
    blend_mask = a.new_zeros(dim_els)
    blend_mask[b_start:b_end] = b_blend_max
    if elslfade > 0:
        blend_mask[b_start : b_start + elslfade] = torch.linspace(
            0.0,
            b_blend_max,
            steps=elslfade + 2,
            device=blend_mask.device,
            dtype=blend_mask.dtype,
        )[1:-1]
    if elsrfade > 0:
        rfade_start = b_end - elsrfade
        blend_mask[rfade_start : rfade_start + elsrfade] = torch.linspace(
            b_blend_max,
            0.0,
            steps=elsrfade + 2,
            device=blend_mask.device,
            dtype=blend_mask.dtype,
        )[1:-1]
    blend_mask = blend_mask.view(
        tuple(dim_els if d == dim else 1 for d in range(a.ndim)),
    )
    return blend_function(a, b, blend_mask, **pass_kwargs(kwargs)).reshape(orig_shape)


def lop_lerp(
    a: torch.Tensor,
    b: torch.Tensor,
    t: torch.tensor | float,
    *,
    a_ratio=1.0,
    b_ratio=1.0,
):
    if not isinstance(t, torch.Tensor):
        t = a.new_full((1,), t)
    return (a_ratio - t.clamp(max=a_ratio)).mul(a).add_(b * (t * b_ratio))


# This is really just a worse SLERP but the results are kind of nice sometimes.
class CosineSimilarityBlend:
    # Thanks, ChatGPT though you did get the ratio reversed.
    @staticmethod
    def blend_chatgpt_orig(
        b: torch.Tensor,
        a: torch.Tensor,
        ratio: float | torch.Tensor,
        *,
        dim: int = -1,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        a_n = a / (a.norm(dim=dim, keepdim=True).clamp_min(eps))
        b_n = b / (b.norm(dim=dim, keepdim=True).clamp_min(eps))

        c = torch.sum(a_n * b_n, dim=dim, keepdim=True)

        s = 2 * ratio - 1
        if not torch.is_tensor(s):
            s = a.new_tensor(s)

        a_ = 1 - c
        alpha = a_ * (a_ - 2 * s**2)
        beta = 2 * a_ * (c + s**2)
        gamma = c**2 - s**2

        disc = beta**2 - 4 * alpha * gamma

        disc = disc.clamp_min(0.0)
        sqrt_disc = torch.sqrt(disc)

        lam1 = (-beta + sqrt_disc) / (2 * alpha).clamp_min(eps)
        lam2 = (-beta - sqrt_disc) / (2 * alpha).clamp_min(eps)

        lam = torch.where((lam1 >= 0) & (lam1 <= 1), lam1, lam2)
        lam = torch.where((lam >= 0) & (lam <= 1), lam, ratio)

        return torch.lerp(b, a, lam.expand_as(a))

    @staticmethod
    def blend_chatgpt(
        a: torch.Tensor,
        b: torch.Tensor,
        ratio: float,
        *,
        dim: int = -1,
        eps: float = 1e-8,
        small_angle: float = 1e-4,
        opp_eps: float = 1e-6,
    ) -> torch.Tensor:
        # --- normalize directions ---
        mag_a = a.norm(dim=dim, keepdim=True).clamp_min(eps)
        mag_b = b.norm(dim=dim, keepdim=True).clamp_min(eps)
        a_n = a / mag_a
        b_n = b / mag_b

        # cosine & angle between a and b
        cos_ab = (a_n * b_n).sum(dim=dim, keepdim=True).clamp(-1.0, 1.0)
        theta = torch.acos(cos_ab)

        # map blend ratio -> fraction along the arc
        # we want angle from a -> out = theta * t
        t = ratio if torch.is_tensor(ratio) else a.new_tensor(ratio)

        # handle exact-opposite case: fallback to lerp then renorm
        opp_mask = torch.abs(cos_ab + 1) < opp_eps
        if opp_mask.any():
            # simple normalized lerp + renormalize
            lerp_dir = (1 - t) * a_n + t * b_n
            lerp_dir /= lerp_dir.norm(dim=dim, keepdim=True).clamp_min(eps)
            # magnitude later will apply
            a_n = torch.where(opp_mask, lerp_dir, a_n)
            b_n = torch.where(opp_mask, b_n, b_n)  # no-op but keeps shapes aligned
            theta = torch.where(
                opp_mask,
                torch.acos((a_n * b_n).sum(dim=dim, keepdim=True)),
                theta,
            )

        # for very small angles, do lerp+renormalize
        lerp_mask = theta < small_angle
        if lerp_mask.any():
            lerp_dir = (1 - t) * a_n + t * b_n
            lerp_dir /= lerp_dir.norm(dim=dim, keepdim=True).clamp_min(eps)
            # override only where theta is small
            a_n = torch.where(lerp_mask, lerp_dir, a_n)
            b_n = torch.where(lerp_mask, b_n, b_n)
            cos_ab = (a_n * b_n).sum(dim=dim, keepdim=True).clamp(-1, 1)
            theta = torch.acos(cos_ab)

        # now true SLERP coefficients
        sin_theta = torch.sin(theta).clamp_min(eps)
        coef_a = torch.sin((1 - t) * theta) / sin_theta
        coef_b = torch.sin(t * theta) / sin_theta

        dir_out = coef_a * a_n + coef_b * b_n

        # --- geometric magnitude interpolation ---
        log_a = torch.log(mag_a)
        log_b = torch.log(mag_b)
        log_out = (1 - t) * log_a + t * log_b
        mag_out = torch.exp(log_out)

        return dir_out * mag_out

    @staticmethod
    def blend_deepseek(
        a: torch.Tensor,
        b: torch.Tensor,
        ratio: float,
        *,
        dim: int = -1,
        eps=1e-08,
        threshold=1e-06,
    ) -> torch.Tensor:
        if not torch.is_tensor(ratio):
            ratio = a.new_tensor(ratio)

        # Compute magnitudes of a and b along the specified dimension
        mag_a = torch.linalg.vector_norm(a, p=2, dim=dim, keepdim=True).add_(eps)
        mag_b = torch.linalg.vector_norm(b, p=2, dim=dim, keepdim=True).add_(eps)

        # Avoid division by zero during normalization
        a_norm = a / mag_a
        b_norm = b / mag_b

        # Compute cosine similarity (dot product of normalized vectors)
        d = (a_norm * b_norm).sum(dim=dim, keepdim=True).clamp_(-1.0, 1.0)

        # Compute angle between a_norm and b_norm
        theta = torch.acos(d)

        # Calculate desired cosine similarity with b (s_b) from blend ratio
        s_b = (2.0 * ratio - 1.0).clamp_(-1.0, 1.0)

        # Compute angle from result to b based on s_b
        angle_from_b = torch.acos(s_b)

        # Calculate interpolation parameter t_val
        t_val = (1.0 - angle_from_b / theta).clamp_(0.0, 1.0)

        # Precompute sin_theta for slerp
        sin_theta = torch.sin(theta)

        # Linear interpolation fallback for small sin_theta
        linear_part_norm = torch.lerp(a_norm, b_norm, t_val)
        # linear_part_norm = (1.0 - t_val) * a_norm + t_val * b_norm

        # Slerp computation
        sin_t_theta = torch.sin(t_val * theta)
        sin_comp_theta = torch.sin((1.0 - t_val) * theta)
        slerp_denom = sin_theta + eps  # Avoid division by zero
        slerp_part_norm = (sin_comp_theta / slerp_denom) * a_norm + (
            sin_t_theta / slerp_denom
        ) * b_norm

        # Choose slerp unless sin_theta is too small (use linear then)
        v_norm = torch.where(sin_theta < threshold, linear_part_norm, slerp_part_norm)

        # Linearly interpolate magnitude
        mag = torch.lerp(mag_a, mag_b, ratio)

        # Scale normalized vector by interpolated magnitude
        return v_norm * mag

    _DEFAULT_BACKEND = "chatgpt"
    _BACKENDS = {  # noqa: RUF012
        "altslerp": altslerp,
        "deepseek": blend_deepseek,
        "chatgpt": blend_chatgpt,
        "chatgpt_orig": blend_chatgpt_orig,
    }

    @classmethod
    def blend(
        cls,
        a: torch.Tensor,
        b: torch.Tensor,
        t: float | torch.Tensor,
        *args: Any,
        backend: str = _DEFAULT_BACKEND,
        **kwargs: Any,
    ) -> torch.Tensor:
        fun = cls._BACKENDS.get(backend)
        if fun is None:
            errstr = f"Bad cosine similarity blend backend {backend}, must be one of {tuple(cls._BACKENDS)}"
            raise ValueError(errstr)
        return fun(a, b, t, *args, **kwargs)

    @classmethod
    def blend_avg(
        cls,
        a: torch.Tensor,
        b: torch.Tensor,
        t: float | torch.Tensor,
        *,
        dims: Sequence[int] = (-1, -2),
        **kwargs: Any,
    ) -> torch.Tensor:
        kwargs = pass_kwargs(kwargs)
        dims = tuple(dims)
        multiplier = 1.0 / len(dims)
        result = None
        for dim in dims:
            curr_result = cls.blend(a, b, t, dim=dim, **kwargs).mul_(multiplier)
            result = curr_result if result is None else result.add_(curr_result)
        return result

    @classmethod
    def blend_flat(
        cls,
        a: torch.Tensor,
        b: torch.Tensor,
        t: float | torch.Tensor,
        *,
        start_dim: int = 0,
        end_dim: int = 1,
        **kwargs: Any,
    ) -> torch.Tensor:
        if a.shape != b.shape:
            raise ValueError("Tensor shape mismatch, a and b must be the same shape")
        if start_dim < 0:
            start_dim = a.ndim + start_dim
        if end_dim < 0:
            end_dim = a.ndim + end_dim
        if start_dim < 0 or end_dim < 0 or start_dim >= a.ndim or end_dim >= a.ndim:
            raise ValueError("Bad start/end_dim parameters")
        kwargs = pass_kwargs(kwargs)
        orig_shape = a.shape
        a = a.flatten(start_dim=start_dim, end_dim=end_dim)
        b = b.flatten(start_dim=start_dim, end_dim=end_dim)
        if isinstance(t, torch.Tensor) and t.ndim == len(orig_shape):
            t = t.flatten(start_dim=start_dim, end_dim=end_dim)
        return cls.blend(
            a,
            b,
            t,
            dim=start_dim,
            **kwargs,
        ).reshape(orig_shape)


cosine_similarity_blend = CosineSimilarityBlend.blend
cosine_similarity_blend_avg = CosineSimilarityBlend.blend_avg
cosine_similarity_blend_flat = CosineSimilarityBlend.blend_flat


def blend_blend(
    a: torch.Tensor,
    b: torch.Tensor,
    t: float | torch.Tensor,
    *,
    blend_mode_a: str | Callable = "lerp",
    blend_mode_b: str | Callable = "cosinesimilarity_flat_spatdims",
    blend_blend: float | torch.Tensor = 0.5,
    blend_mode_blend: str | Callable = "lerp",
    blend_a_kwargs: dict | None = None,
    blend_b_kwargs: dict | None = None,
    blend_blend_kwargs: dict | None = None,
) -> torch.Tensor:
    fun_a, fun_b, fun_blend = (
        get_blend_function(bm) for bm in (blend_mode_a, blend_mode_b, blend_mode_blend)
    )
    if not torch.is_tensor(blend_blend):
        blend_blend = a.new_tensor(blend_blend)
    return fun_blend(
        fun_a(a, b, t, **({} if blend_a_kwargs is None else blend_a_kwargs)),
        fun_b(a, b, t, **({} if blend_b_kwargs is None else blend_b_kwargs)),
        blend_blend,
        **({} if blend_blend_kwargs is None else blend_blend_kwargs),
    )


def ortho_blend(
    a: torch.Tensor,
    b: torch.Tensor,
    t: torch.Tensor | float,
    *,
    blend_mode: str | Callable | None = None,
    proj_scale: float = -1.0,
    ortho_scale: float = 1.0,
    start_dim: int = 1,
    end_dim: int = -1,
    rescale_limit: float = 0.0,
    # a, b, blend or None
    rescale_result_mode: str | None = None,
    # When rescale_target mode is blend, will use blend_mode if None.
    rescale_result_blend_mode: str | Callable | None = None,
    # LERP if None.
    dyn_result_blend_mode: str | Callable | None = None,
    dyn_ortho_mode: bool = False,
    dyn_min_scale: float = 0.0,
    dyn_max_scale: float = 1.0,
    # Can only be used when the flattened tensor has 4 dimensions left.
    smooth_factor_kernel_size: int | tuple[int, ...] = 0,
    ortho_verbose: bool = False,
    eps: float = 1e-06,
) -> torch.Tensor:
    orig_shape = a.shape
    if not isinstance(smooth_factor_kernel_size, tuple):
        smooth_factor_kernel_size = (smooth_factor_kernel_size | 1,)
    else:
        smooth_factor_kernel_size = tuple(sz | 1 for sz in smooth_factor_kernel_size)
    ndim = a.ndim
    if start_dim < 0:
        start_dim = max(0, min(ndim + start_dim, ndim - 1))
    if end_dim < 0:
        end_dim = max(0, min(ndim + end_dim, ndim - 1))
    if start_dim > end_dim:
        start_dim, end_dim = end_dim, start_dim
    if not isinstance(t, torch.Tensor):
        t = a.new_tensor(t)
        sync_t = False
    else:
        t = t.broadcast_to(a.shape)
        sync_t = True
    if sync_t:
        t = t.flatten(start_dim=start_dim, end_dim=end_dim)
    a = a.flatten(start_dim=start_dim, end_dim=end_dim)
    b = b.flatten(start_dim=start_dim, end_dim=end_dim)
    if end_dim != ndim - 1:
        a = a.movedim(start_dim, -1)
        b = b.movedim(start_dim, -1)
        if sync_t:
            t = t.movedim(start_dim, -1)
    if start_dim == 0:
        a = a.unsqueeze(0)
        b = b.unsqueeze(0)
        if sync_t:
            t = t.unsqueeze(0)
    b_normed = b.norm(dim=-1, keepdim=True) if rescale_limit else None
    proj = ortho_projection(a, b, dim=(-1,), eps=eps)
    if proj_scale != 1:
        proj *= proj_scale
    b_ortho = proj.add_(b if ortho_scale == 1.0 else b * ortho_scale)
    if b_normed is not None:
        rescale_limit = abs(rescale_limit)
        if rescale_limit == 1:
            rescale_limit += eps
        b_ortho_normed = b_ortho.norm(dim=-1, keepdim=True)
        b_ortho_normed += eps
        b_normed /= b_ortho_normed
        b_normed = b_normed.clamp_(-rescale_limit, rescale_limit)
        b_ortho *= b_normed
    if blend_mode is None:

        def blend_function(a, b, t):
            return (b * t).add_(a)
    else:
        blend_function = get_blend_function(blend_mode)
    ortho_result = blend_function(a, b_ortho, t)
    rr_blend_function = None
    if rescale_result_mode == "a":
        rescale_result_target = a
    elif rescale_result_mode == "b":
        rescale_result_target = b
    elif rescale_result_mode == "blend":
        rr_blend_function = (
            get_blend_function(rescale_result_blend_mode) or blend_function
        )
        rescale_result_target = rr_blend_function(a, b, t)
    else:
        rescale_result_target = None
    if rr_blend_function is None:
        rr_blend_function = blend_function
    if rescale_result_target is not None:
        result_norm = ortho_result.norm(dim=-1, keepdim=True).add_(eps)
        target_norm = rescale_result_target.norm(dim=-1, keepdim=True)
        target_norm /= result_norm
        ortho_result *= target_norm
    if b_normed is not None and dyn_ortho_mode:
        vanilla_result = (
            rr_blend_function(a, b, t)
            if rescale_result_mode != "blend"
            else rescale_result_target
        )
        dyn_blend_function = get_blend_function(dyn_result_blend_mode) or torch.lerp
        ortho_factor = (
            (1.0 - ((b_normed - 1.0) / (rescale_limit - 1.0)).clamp_(0.0, 1.0))
            .add_(dyn_min_scale)
            .mul_(dyn_max_scale - dyn_min_scale)
        )
        if smooth_factor_kernel_size not in {0, 1}:
            if ortho_factor.ndim < 3:
                raise ValueError(
                    f"Can't use smooth_factor_kernel_size when ortho_factor has less than 3 dimensions. It has shape: {ortho_factor.shape}",
                )
            pad_sizes = tuple((sz - 1) // 2 for sz in smooth_factor_kernel_size)
            target_dim = -3 if ortho_factor.ndim > 3 else -2
            pool_fun = (
                torch.nn.functional.avg_pool2d
                if target_dim == -3
                else torch.nn.functional.avg_pool1d
            )
            ortho_factor = (
                pool_fun(
                    ortho_factor.movedim(-1, target_dim),
                    kernel_size=smooth_factor_kernel_size,
                    stride=1,
                    padding=pad_sizes,
                )
                .movedim(target_dim, -1)
                .clamp_(dyn_min_scale, dyn_max_scale)
            )
        ortho_result = dyn_blend_function(vanilla_result, ortho_result, ortho_factor)
        if ortho_verbose:
            tqdm.write(
                f"ORTHO BLEND: b_norm min/max={b_normed.aminmax()}, avg: {ortho_factor.mean().item():.5f}, min: {ortho_factor.min().item():.5f}, max: {ortho_factor.max().item():.5f}",
            )
    if end_dim != ndim - 1:
        ortho_result = ortho_result.movedim(-1, start_dim)
    return ortho_result.reshape(orig_shape)


def symmetric_ortho_blend(
    a: torch.Tensor,
    b: torch.Tensor,
    t: torch.Tensor,
    *,
    symmetric_strength: float = 1.0,
    symmetric_deduce_mode: bool = False,
    **kwargs: Any,
) -> torch.Tensor:
    kwargs = pass_kwargs(kwargs)
    blended = ortho_blend(a, b, t, **kwargs)
    if symmetric_strength == 0.0:
        return blended
    b_ortho = blended.sub_(a)
    if symmetric_deduce_mode:
        b_proj = b - b_ortho
        # Projection would theoretically be the same for both, in the simple case at least?
        # Actually, probably not. Oh well, this is here as an option now.
        a_ortho = a - b_proj
    else:
        a_ortho = ortho_blend(b, a, a.new_tensor(1.0), **kwargs) - b
    a_proj = a - a_ortho
    return a_proj.mul_(1.0 - symmetric_strength).add_(a_ortho).add_(b_ortho)


def contrastive_ortho_cfg_base_a(
    a: torch.Tensor,
    b: torch.Tensor,
    t: float | torch.Tensor = 1.0,
    *,
    a_blend: float = 1.0,
    b_blend: float = 1.0,
    b_blend_sub_a_scale: float = 1.0,
    a_blend_sub_b_scale: float = 1.0,
    a_ortho_scale: torch.Tensor | float = 1.0,
    b_ortho_scale: torch.Tensor | float = 1.0,
    a_blend_kwargs: dict | None = None,
    b_blend_kwargs: dict | None = None,
    # If a is cond and b is cond - uncond (CFG diff), you could
    # set this to -1.0 to get b=uncond
    b_from_a_scale: float = 0.0,
    # One of: add, lerp, add_t, lerp_t
    # When using _t modes, swaps t and b_from_a_scale.
    b_from_a_mode: str = "add",
    output_base_mode: str = "a",
    # a, b, None or a tensor reference
    final_rescale_target: str | torch.Tensor | None = None,
    final_rescale_energy: float = 1.0,
    # Should be left at 0.
    final_rescale_ortho_blend: float = 0.0,
    final_rescale_strength: float = 1.0,
    final_rescale_kwargs: dict | None = None,
    diff_only: bool = False,
    **kwargs: Any,
) -> torch.Tensor:
    kwargs = pass_kwargs(kwargs)
    t_is_tensor = isinstance(t, torch.Tensor)
    if not t_is_tensor:
        if t == 0.0:
            return a
    else:
        t = t.broadcast_to(a.shape)

    if b_from_a_scale != 0:
        if b_from_a_mode.endswith("_t"):
            b_from_a_mode = b_from_a_mode[:-2]
            t, b_from_a_scale = b_from_a_scale, t
            t_is_tensor = isinstance(t, torch.Tensor)
            if isinstance(b_from_a_scale, torch.Tensor):
                b_from_a_scale = b_from_a_scale.broadcast_to(a.shape)
        if b_from_a_mode == "add":
            b = (b * b_from_a_scale).add_(a)
        elif b_from_a_mode == "lerp":
            b = a.lerp(b, b_from_a_scale)
        else:
            raise ValueError("Bad b_from_a_mode")

    # Extract features unique to b (b orthogonal to a)
    b_blend_kwargs = kwargs if b_blend_kwargs is None else kwargs | b_blend_kwargs
    b_ortho = ortho_blend(a, b, a.new_tensor(b_blend), **b_blend_kwargs).sub_(
        a if b_blend_sub_a_scale == 1.0 else a * b_blend_sub_a_scale,
    )
    if isinstance(b_ortho_scale, torch.Tensor) or b_ortho_scale != 1.0:
        b_ortho *= (
            b_ortho_scale.broadcast_to(b_ortho)
            if isinstance(b_ortho_scale, torch.Tensor)
            else b_ortho_scale
        )

    # Extract features unique to a (a orthogonal to b)
    a_blend_kwargs = kwargs if a_blend_kwargs is None else kwargs | a_blend_kwargs
    a_ortho = ortho_blend(b, a, a.new_tensor(a_blend), **a_blend_kwargs).sub_(
        b if a_blend_sub_b_scale == 1.0 else b * a_blend_sub_b_scale,
    )
    if isinstance(a_ortho_scale, torch.Tensor) or a_ortho_scale != 1.0:
        a_ortho *= (
            a_ortho_scale.broadcast_to(a_ortho)
            if isinstance(a_ortho_scale, torch.Tensor)
            else a_ortho_scale
        )

    # Create the contrastive guidance vector
    # Push towards the a-unique features, pull away from the b-unique features
    guidance = a_ortho.sub_(b_ortho)

    if t_is_tensor or t != 1.0:
        guidance *= t
    output_base = a if output_base_mode == "a" else b
    if (
        not isinstance(final_rescale_target, torch.Tensor)
        and final_rescale_target not in {"a", "b", "mid"}
    ) or final_rescale_strength == 0.0:
        return guidance if diff_only else guidance.add_(output_base)
    result = guidance.add_(output_base)
    final_rescale_kwargs = (
        kwargs | final_rescale_kwargs
        if final_rescale_kwargs is not None
        else kwargs.copy()
    )
    final_rescale_kwargs["rescale_result_mode"] = "b"
    if "rescale_limit" not in final_rescale_kwargs:
        final_rescale_kwargs["rescale_limit"] = 2.0
    if isinstance(final_rescale_target, torch.Tensor):
        target_b = final_rescale_target.broadcast_to(result.shape)
    elif final_rescale_target == "b":
        target_b = b
    elif final_rescale_target == "mid":
        target_b = a.lerp(b, 0.5)
    else:
        target_b = a
    if final_rescale_energy != 1.0:
        target_b = target_b * final_rescale_energy
    final_result = ortho_blend(
        result,
        target_b,
        result.new_tensor(final_rescale_ortho_blend),
        **final_rescale_kwargs,
    )
    if final_rescale_strength != 1.0:
        final_result = (final_result - result).mul_(final_rescale_strength).add_(result)
    return final_result - output_base if diff_only else final_result


def ortho_cfg_new(
    a: torch.Tensor,
    b: torch.Tensor,
    t: float | torch.Tensor = 1.0,
    *,
    blend_mode: str | Callable = torch.lerp,
    a_scale: float = 1.0,
    b_scale: float = 1.0,
    # If b is a CFG diff, you can use -1.0 here to get uncond.
    b_from_a_scale: float = 0.0,
    # Happens after b_from_a_scale is applied.
    reverse_ab: bool = False,
    dims: int | Sequence[int] = 1,
    **kwargs: Any,
) -> torch.Tensor:
    kwargs = pass_kwargs(kwargs)
    blend_function = get_blend_function(blend_mode)
    dims = (dims,) if isinstance(dims, int) else tuple(dims)
    if b_from_a_scale != 0:
        b = (b * b_from_a_scale).add_(a)
    if reverse_ab:
        a, b = b, a
    a_par = ortho_projection(b, a, dim=dims)
    if a_scale == 0:
        a_new = a_par.clone()
    elif a_scale != 1.0:
        a_new = (a - a_par).mul_(a_scale).add_(a_par)
    else:
        a_new = a.clone()
    b_new = a_par.clone() if b_scale == 0 else (b - a_par).mul_(b_scale).add_(a_par)
    return blend_function(a_new, b_new, t, **kwargs)


# Shortest path circular interpolation (with the default params)
def sp_circular_interpolation(
    a: torch.Tensor,
    b: torch.Tensor,
    t: torch.Tensor | float,
    *,
    period: float | None = 2.0 * torch.pi,
    period_scale: float = 1.0,
    # Optional: lock the final output inside the bounds
    wrap_result: bool = False,
    # Only needed if wrap_result is True
    lower_bound: float | None = None,
    lower_bound_scale: float = 1.0,
    start_dim: int = 1,
    end_dim: int | None = None,
    elementwise: bool = False,
    minimize_range: bool = False,
    diff_preserve_sign: bool = False,
    result_preserve_sign: bool = False,
    eps: float = 1e-08,
) -> torch.Tensor:
    if period is None:
        if start_dim < 1:
            start_dim = a.ndim + start_dim
        end_dim = (
            a.ndim
            if end_dim is None
            else (a.ndim + end_dim if end_dim < 0 else end_dim)
        ) + 1
        dims = tuple(range(start_dim, end_dim))
        period = (torch.minimum if minimize_range else torch.maximum)(
            a.abs()
            if elementwise
            else a.abs().amax(
                dim=dims,
                keepdim=True,
            ),
            b.abs()
            if elementwise
            else b.abs().amax(
                dim=dims,
                keepdim=True,
            ),
        )
        period = period.mul_(2.0).clamp_min_(eps)
    else:
        period = max(eps, abs(period))
    if period_scale != 1.0:
        period = period * period_scale
    if wrap_result and lower_bound is None:
        lower_bound = period * (-0.5 * lower_bound_scale)
    diff_orig = diff = b - a
    half_period = period * 0.5

    # Wrap the difference to the shortest path around the "circle"
    diff = diff + half_period
    diff %= period
    diff -= half_period
    if diff_preserve_sign:
        diff = diff.copysign_(diff_orig)

    diff *= t.broadcast_to(a.shape) if isinstance(t, torch.Tensor) else t
    result = diff.add_(a)

    if wrap_result:
        result_orig = result
        result = result - lower_bound
        result %= period
        result += lower_bound
        if result_preserve_sign:
            result = result.copysign_(result_orig)
    return result


def chain_blend(
    a: torch.Tensor,
    b: torch.Tensor,
    *args: Any,
    chain_iterations: int = 1,
    chain_blend_mode: str | Callable = torch.lerp,
    **kwargs: Any,
) -> torch.Tensor:
    if chain_iterations < 1:
        return a.clone()
    fun = get_blend_function(chain_blend_mode)
    kwargs = pass_kwargs(kwargs)
    for _ in range(chain_iterations):
        b = fun(a, b, *args, **kwargs)
    return b


def pct_limit_blend(
    a: torch.Tensor,
    b: torch.Tensor,
    *args: Any,
    base_a: bool = True,
    diff_limit: float = 0.25,
    eps: float = 1e-07,
    blend_mode: str | Callable = torch.lerp,
    dim: int | Sequence[int] | None = None,
    # Only applies in elementwise mode (dim=None)
    prevent_sign_flip: bool = False,
    # Negative values disable soft clamp for that specific constraint.
    # Higher stiffness -> approach the limit more closely before values warp.
    pct_clamp_stiffness: float = 10.0,
    sign_clamp_stiffness: float = 10.0,
    **kwargs: Any,
) -> torch.Tensor:
    if a.ndim < 2:
        raise ValueError("Blend function requires 2+ dimensions")
    if diff_limit < 0:
        raise ValueError("diff_limit must be positive")

    blend_function = get_blend_function(blend_mode)
    br = blend_function(a, b, *args, **pass_kwargs(kwargs))
    base = a if base_a else b

    if diff_limit == 0:
        return base.clone()

    if dim is not None:
        diff = br.sub_(base)
        diff_norm = torch.linalg.vector_norm(diff, dim=dim, keepdim=True)
        max_norm = (
            torch.linalg.vector_norm(base, dim=dim, keepdim=True)
            .mul_(diff_limit)
            .clamp_min_(eps)
        )

        if pct_clamp_stiffness >= 0:
            # Soft clamp the magnitude of the difference
            soft_diff_norm = soft_clamp(
                diff_norm,
                min_val=0.0,
                max_val=max_norm,
                stiffness=pct_clamp_stiffness,
            )
            scale = soft_diff_norm.div_(diff_norm.clamp_min_(eps))
        else:
            # Hard clamp the scale
            scale = max_norm.div_(diff_norm.clamp_min_(eps)).clamp_max_(1.0)

        return diff.mul_(scale).add_(base)

    # Elementwise handling.
    if prevent_sign_flip:
        # Create bounds using infinity so we ONLY restrict the zero-crossing
        mask = base >= 0
        sign_lower = torch.where(mask, 0.0, -torch.inf)
        sign_upper = torch.where(mask, torch.inf, 0.0)

        if sign_clamp_stiffness >= 0:
            br = soft_clamp(br, sign_lower, sign_upper, stiffness=sign_clamp_stiffness)
        else:
            br = br.clamp_(min=sign_lower, max=sign_upper)

    max_diff = base.abs().mul_(diff_limit).clamp_min_(eps)
    lower_bound = base - max_diff
    upper_bound = base + max_diff

    if pct_clamp_stiffness < 0:
        return br.clamp_(min=lower_bound, max=upper_bound)
    return soft_clamp(br, lower_bound, upper_bound, stiffness=pct_clamp_stiffness)


def moment_aligned_blend(
    a: torch.Tensor,
    b: torch.Tensor,
    *args: Any,
    blend_mode: str | Callable = torch.lerp,
    base_a: bool = True,
    mean_scale: float = 1.0,
    std_scale: float = 1.0,
    dim: int | Sequence[int] | None = None,
    eps: float = 1e-07,
    **kwargs: Any,
) -> torch.Tensor:
    blend_function = get_blend_function(blend_mode)
    kwargs = pass_kwargs(kwargs)

    if mean_scale == 0.0 and std_scale == 0.0:
        return blend_function(a, b, *args, **kwargs)

    if dim is None:
        dim = tuple(range(1, a.ndim))

    target, base = (b, a) if base_a else (a, b)
    mean_target = target.mean(dim=dim, keepdim=True)

    # Centering here is always necessary. We will add the mean back if mean_scale is 0.
    aligned = target - mean_target
    if std_scale != 0.0:
        std_target = target.std(dim=dim, keepdim=True).clamp_min_(eps)
        std_base = base.std(dim=dim, keepdim=True).clamp_min_(eps)
        std_goal = std_base if std_scale == 1 else std_target.lerp(std_base, std_scale)
        aligned *= std_goal.div_(std_target)
        del std_target, std_base, std_goal
    if mean_scale != 0.0:
        mean_base = base.mean(dim=dim, keepdim=True)
        mean_goal = (
            mean_base if mean_scale == 1 else mean_target.lerp_(mean_base, mean_scale)
        )
        del mean_base
    else:
        mean_goal = mean_target
    aligned += mean_goal
    del mean_goal, mean_target, base, target

    return blend_function(
        a if base_a else aligned,
        aligned if base_a else b,
        *args,
        **kwargs,
    )


# Standard LERP, but the weights are forced to preserve a variance of 1.
def pythagorean_lerp(
    a: torch.Tensor,
    b: torch.Tensor,
    t: float | torch.Tensor,
    *,
    growth_power: float = 0.0,
    # 0 disables variance clamping.
    max_variance: float = 0.0,
    # Zero or negative values disable soft clamping.
    stiffness: float = 10.0,
    # Generally should be left at 1. Only applies when clamping variance.
    magnitude_min: float = 1.0,
    # Using non-default power will result in something completely different from
    # Pythagorean LERP. These generally should be left on the defaults.
    power: float = 2.0,
    inv_power: float | None = None,
    eps: float = 1e-08,
) -> torch.Tensor:
    if inv_power is None:
        inv_power = 1.0 / power
    if not isinstance(t, torch.Tensor):
        t = a.new_tensor(t)
    t_inv = 1.0 - t

    # Calculate how much the variance would shrink.
    raw_magnitude = magnitude = (
        t_inv.abs()
        .pow_(power)
        .add_(t.abs().pow_(power))
        .pow_(inv_power)
        .clamp_min_(eps)
    )
    if growth_power != 1.0:
        magnitude = raw_magnitude**growth_power
    if max_variance != 0:
        magnitude = soft_clamp(
            magnitude,
            min_val=magnitude_min,
            max_val=max_variance,
            stiffness=stiffness,
        )
    if magnitude is raw_magnitude:
        w_a, w_b = t_inv, t
    else:
        factor = (
            raw_magnitude
            if magnitude is raw_magnitude
            else magnitude.div_(
                raw_magnitude.abs().clamp_min_(eps).copysign(raw_magnitude),
            )
        )
        w_a, w_b = t_inv * factor, t * factor
    return (a * w_a).add_(b * w_b)


def log_power_interpolation(
    a: torch.Tensor,
    b: torch.Tensor,
    t: float | torch.Tensor,
    *,
    # To only use magnitude, enable this and set power to 1.
    abs_inputs: bool = False,
    # One of:
    #   blend, reference (reference must be supplied), a, b, leave, abs
    sign_mode: str = "blend",
    reference: torch.Tensor | None = None,
    blend_mode: str | Callable = torch.lerp,
    sign_blend_mode: str | Callable | None = None,
    # Used to break ties where the sign reference is exactly 0.
    # Disabled when set to None.
    sign_bias_a: bool | None = None,
    power: float | None = 2.0,
    inv_power: float | None = None,
    # Multiplicative scaling applied after power and/or log.
    gain_a: float = 1.0,
    gain_b: float = 1.0,
    blend_sign_a: bool = False,
    blend_sign_b: bool = False,
    gain_result: float = 1.0,
    # Only used when positive and > eps.
    knee_scale: float | None = None,
    inv_knee_scale: float | None = None,
    log_power: float | None = 0.0,
    # Ignored if log_power is set and an abs value < eps.
    inv_log_power: float | None = None,
    eps: float | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    if gain_result == 0:
        return torch.zeros_like(a)
    eps = get_eps(ref=a, eps=eps)
    kwargs = pass_kwargs(kwargs)
    blend_function = get_blend_function(blend_mode)
    a_orig, b_orig = a, b
    zero_power = abs(power) < eps if power is not None else None
    use_log = log_power is not None
    zero_log_power = use_log and abs(log_power) < eps
    inv_log_power = None if not use_log or zero_log_power else 1 / log_power
    need_abs = (
        abs_inputs or use_log or (power is not None and not float(power).is_integer())
    )
    use_knee = knee_scale is not None and knee_scale > eps
    inv_knee_scale = (
        1.0 / knee_scale if use_knee and inv_knee_scale is None else inv_knee_scale
    )
    if inv_knee_scale == 0:
        return torch.zeros_like(a)
    if need_abs:
        a, b = a.abs(), b.abs()
        a_cloned = b_cloned = True
    else:
        a_cloned = b_cloned = False
    if use_knee:
        a = (a.mul_ if a_cloned else a.mul)(knee_scale)
        b = (b.mul_ if b_cloned else b.mul)(knee_scale)
        a_cloned = b_cloned = True
    if use_log:
        # Guaranteed to be cloned here.
        if zero_log_power:
            a, b = a.log1p_(), b.log1p_()
        else:
            a = a.add_(1.0).pow_(log_power).sub_(1.0).div_(log_power)
            b = b.add_(1.0).pow_(log_power).sub_(1.0).div_(log_power)
    if power is not None and power != 1.0:
        if inv_power is None:
            inv_power = 1 if zero_power else 1 / power
        a = (a.pow_ if a_cloned else a.pow)(power)
        b = (b.pow_ if b_cloned else b.pow)(power)
        a_cloned = b_cloned = True
    if blend_sign_a:
        a = (a.copysign_ if a_cloned else a.copysign)(a_orig)
        a_cloned = True
    if blend_sign_b:
        b = (b.copysign_ if b_cloned else b.copysign)(b_orig)
        b_cloned = True
    if gain_a != 1:
        a = (a.mul_ if a_cloned else a.mul)(gain_a)
    if gain_b != 1:
        b = (b.mul_ if b_cloned else b.mul)(gain_b)
    orig_blend_result = blend_function(a, b, t, **kwargs)
    if gain_result != 1:
        orig_blend_result *= gain_result
    blended_mag = orig_blend_result.abs()
    if inv_power is not None and inv_power != 1:
        blended_mag **= inv_power
    if use_log:
        if zero_log_power:
            blended_mag = blended_mag.expm1_()
        else:
            blended_mag = (
                blended_mag.mul_(log_power)
                .add_(1.0)
                .clamp_min_(eps)
                .pow_(inv_log_power)
                .sub_(1.0)
            )
    if use_knee and inv_knee_scale and inv_knee_scale != 1:
        blended_mag *= inv_knee_scale
    if sign_mode == "abs":
        return blended_mag
    if sign_mode != "blend":
        reference = {
            "reference": reference,
            "leave": orig_blend_result,
            "a": a_orig,
            "b": b_orig,
        }.get(sign_mode)
        if reference is None:
            raise ValueError("Missing reference or unknown sign mode")
    else:
        # sign_mode == "blend"
        sign_blend_function = get_blend_function(sign_blend_mode) or blend_function
        reference = sign_blend_function(a_orig, b_orig, t, **kwargs)
    if sign_bias_a is not None:
        fallback_signs = torch.where(
            (a_orig if sign_bias_a else b_orig).signbit(),
            1.0,
            -1.0,
            out=torch.empty_like(reference),
        )
        reference = torch.where(reference == 0, fallback_signs, reference)
    return blended_mag.copysign_(reference)


def rms_extrapolation(
    a: torch.Tensor,
    b: torch.Tensor,
    t: float | torch.Tensor,
    *,
    blend_mode: str | Callable = torch.lerp,
    # One of a, b, mid, absmid, reference, blend
    reference_mode: str = "b",
    reference_blend_mode: str | Callable | None = None,
    reference_blend: float | torch.Tensor | None = None,
    reference: torch.Tensor | None = None,
    # One of atob, btoa, mid, absmid, reference, blend
    # reference and blend modes use the same reference as reference_mode.
    normalize_input_mode: str = "mid",
    normalize_strength_input: float = 0.0,
    normalize_strength_output: float = 1.0,
    # If unset, will default to per-channel dimensions for 3d+ shapes, otherwise per-batch (if possible).
    dims: int | Sequence[int] | None = None,
    power: float = 2.0,
    rms_power: float = 1.0,
    inv_power: float | None = None,
    # Applied after power.
    rms_multiplier: float = 1.0,
    center_strength_input: float = 0.0,
    center_strength_output: float = 0.0,
    eps: float | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    eps = get_eps(ref=a, eps=eps)
    if dims is None:
        start_dim = 2 if a.ndim > 2 else min(a.ndim, 1)
        dims = tuple(range(start_dim, a.ndim))
    elif isinstance(dims, int):
        dims = (dims,)
    else:
        dims = tuple(dims)
    kwargs = pass_kwargs(kwargs)
    if inv_power is None:
        inv_power = 1.0 / power

    def get_scaler(
        *,
        ref: torch.Tensor,
        target: torch.Tensor,
        center_strength: float = 0.0,
        strength: float = 1.0,
    ) -> torch.Tensor:
        if center_strength != 0:
            ref_mean = ref.mean(dim=dims, keepdim=True)
            target_mean = target.mean(dim=dims, keepdim=True)
            if center_strength != 1:
                ref_mean *= center_strength
                target_mean *= center_strength
            ref = (ref - ref_mean).abs_()
            target = (target - target_mean).abs_()
        else:
            ref, target = ref.abs(), target.abs()
        ref_energy = ref.pow_(power).mean(dim=dims, keepdim=True).pow_(inv_power)
        target_energy = (
            target.pow_(power)
            .mean(dim=dims, keepdim=True)
            .pow_(inv_power)
            .clamp_min_(eps)
        )
        scaler = ref_energy.div_(target_energy)
        if rms_power != 1.0:
            scaler **= rms_power
        if rms_multiplier != 1.0:
            scaler *= rms_multiplier
        if strength != 1:
            scaler = scaler.sub_(1).mul_(strength).add_(1.0).relu_()
        return scaler

    blend_function = get_blend_function(blend_mode)
    if not isinstance(t, torch.Tensor):
        t = a.new_tensor(t)
    if normalize_strength_output or (
        normalize_strength_input and normalize_input_mode in ("reference", "blend")
    ):
        if reference_mode == "a":
            ref = a
        elif reference_mode == "b":
            ref = b
        elif reference_mode in {"mid", "absmid"}:
            ref = (
                a.abs().mul_(0.5).add_(b.abs().mul_(0.5))
                if reference_mode == "absmid"
                else a.lerp(b, 0.5)
            )
        elif reference_mode == "reference":
            if reference is None:
                raise ValueError("Reference mode requires a reference to be supplied")
            ref = reference.to(a)
        elif reference_mode == "blend":
            ref_blend_function = (
                (
                    BLENDING_MODES[reference_blend_mode]
                    if isinstance(reference_blend_mode, str)
                    else reference_blend_mode
                )
                if reference_blend_mode is not None
                else blend_function
            )
            ref = ref_blend_function(
                a,
                b,
                reference_blend if reference_blend is not None else t,
                **kwargs,
            )
        else:
            errstr = f"Bad reference_mode {reference_mode}"
            raise ValueError(errstr)
    if normalize_strength_input:
        get_scaler_in = partial(
            get_scaler,
            center_strength=center_strength_input,
            strength=normalize_strength_input,
        )
        if normalize_input_mode in {"reference", "mid", "absmid"}:
            if normalize_input_mode in ("reference", reference_mode):
                ref_in = ref
            elif normalize_input_mode == "absmid":
                ref_in = a.abs().mul_(0.5).add_(b.abs().mul_(0.5))
            else:
                ref_in = a.lerp(b, 0.5)
            a = a * get_scaler_in(ref=ref_in, target=a)
            b = b * get_scaler_in(ref=ref_in, target=b)
        elif normalize_input_mode == "atob":
            a = a * get_scaler(ref=b, target=a)
        elif normalize_input_mode == "btoa":
            b = b * get_scaler(ref=a, target=b)
        else:
            errstr = f"Bad normalize_input_mode {normalize_input_mode}"
            raise ValueError(errstr)
    blended = blend_function(a, b, t, **kwargs)
    if not normalize_strength_output:
        return blended
    blended *= get_scaler(
        ref=ref,
        target=blended,
        center_strength=center_strength_output,
        strength=normalize_strength_output,
    )
    return blended


# AKA SLERP without the similarity check.
def orbit_blend(
    a: torch.Tensor,
    b: torch.Tensor,
    t: float | torch.Tensor,
    *,
    # One of leave, clamp, bsuba, rsuba, rsubb
    excess_mode: str = "leave",
    invert_excess: bool = False,
    stiffness: float = 0.0,
) -> torch.Tensor:
    t_orig = t
    if excess_mode != "leave":
        t = soft_clamp(t, min_val=-1.0, max_val=1.0, stiffness=stiffness)
    angle = t * (math.pi / 2)
    if isinstance(angle, torch.Tensor):
        orbit = a.mul(angle.cos()).add_(b.mul(angle.sin()))
    else:
        orbit = (a * math.cos(angle)).add_(b * math.sin(angle))

    if excess_mode not in {"leave", "clamp"}:
        have_excess = (
            torch.any(t_orig.abs() > 1).detach().cpu().item()
            if isinstance(t_orig, torch.Tensor)
            else abs(t_orig) > 1
        )
    else:
        have_excess = False

    if not have_excess:
        return orbit

    if excess_mode == "bsuba":
        tangent_vector = b - a
    elif excess_mode == "rsuba":
        tangent_vector = orbit - a
    elif excess_mode == "rsubb":
        tangent_vector = orbit - b
    else:
        errstr = f"Unknown excess mode: {excess_mode}"
        raise ValueError(errstr)
    if invert_excess:
        tangent_vector = tangent_vector.neg_()

    # 2. How far out of bounds are we? (0 if t <= 1)
    if isinstance(t_orig, torch.Tensor):
        excess = (t_orig.abs() - 1.0).clamp_min_(0.0).copysign_(t_orig)
    else:
        excess = math.copysign(max(0.0, abs(t_orig) - 1.0), t_orig)

    return orbit.add_(tangent_vector.mul_(excess))


def magnitude_direction_blend(
    a: torch.Tensor,
    b: torch.Tensor,
    t: float | torch.Tensor,
    *,
    direction_blend_mode: str | Callable = torch.lerp,
    magnitude_blend_mode: str | Callable | None = None,
    magnitude_scale: float | torch.Tensor | None = None,
    # One of replace, multiply, add
    magnitude_scale_mode: str = "replace",
    rescale_direction: bool = True,
    # When enabled, uses t for magnitude and magnitude_scale for direction.
    swap_scales: bool = False,
    dim: int = -1,
    eps: float | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    kwargs = pass_kwargs(kwargs)
    magnitude_scale_mode = magnitude_scale_mode.strip().lower()
    if not isinstance(t, torch.Tensor):
        t = a.new_tensor(t)
    if magnitude_scale is None:
        magnitude_scale = t
    elif isinstance(magnitude_scale, torch.Tensor):
        magnitude_scale = magnitude_scale.to(t)
    else:
        magnitude_scale = t.new_tensor(magnitude_scale)
    if magnitude_scale_mode == "multiply":
        magnitude_scale = t * magnitude_scale
    elif magnitude_scale_mode == "add":
        magnitude_scale = t + magnitude_scale
    elif magnitude_scale_mode != "replace":
        raise ValueError("Bad magnitude scale mode")
    bf_d = get_blend_function(direction_blend_mode)
    bf_m = get_blend_function(magnitude_blend_mode) or bf_d
    if swap_scales:
        t, magnitude_scale = magnitude_scale, t
    eps = get_eps(ref=a, eps=eps)
    norm_a, norm_b = (
        torch.linalg.norm(tv, dim=dim, keepdim=True).clamp_min_(eps) for tv in (a, b)
    )
    blended_dir = bf_d(a / norm_a, b / norm_b, t, **kwargs)
    if rescale_direction:
        blended_dir /= torch.linalg.norm(
            blended_dir,
            dim=dim,
            keepdim=True,
        ).clamp_min_(eps)
    blended_mag = bf_m(norm_a, norm_b, magnitude_scale, **kwargs)
    return blended_dir.mul_(blended_mag)


BLEND_FUNCTIONS = {
    "problerp0.25": BlendMode(stochasistic_blend, fuzz=0.25),
    "problerp0.1": BlendMode(stochasistic_blend, fuzz=0.1),
    "problerp0.025": BlendMode(stochasistic_blend, fuzz=0.025),
    "probselect": BlendMode(prob_blend),
    "probselect_channels": BlendMode(prob_blend, collapse_dims=(1,)),
    "probselectsmoothed": BlendMode(prob_blend_smoothed),
    "probselectsmoothed_channels": BlendMode(
        prob_blend_smoothed,
        collapse_dims=(1,),
    ),
    "probselectsmoothed_ks5": BlendMode(prob_blend_smoothed, kernel_size=5),
    "probselectsmoothed_ks9": BlendMode(prob_blend_smoothed, kernel_size=9),
    "probselectsmoothed_ks9_sigma3": BlendMode(
        prob_blend_smoothed,
        kernel_size=9,
        sigma=3.0,
    ),
    "probinject": BlendMode(
        lambda a, b, t, **kwargs: prob_blend(torch.zeros_like(b), b, t, **kwargs).add_(
            a,
        ),
    ),
    "probsubtract_b": BlendMode(
        lambda a, b, t, **kwargs: a - prob_blend(torch.zeros_like(b), b, t, **kwargs),
    ),
    "probcopysign": BlendMode(
        lambda a, b, t: prob_blend(a, b, t).copysign_(a),
    ),
    "gradient": BlendMode(gradient_blend),
    "slice_flat_d1": BlendMode(slice_blend, dim=1, flatten=True),
    "slice_flat_d2": BlendMode(slice_blend, dim=2, flatten=True),
    "slice_d1": BlendMode(slice_blend, dim=1, flatten=False),
    "slice_d2": BlendMode(slice_blend, dim=2, flatten=False),
    "slice_d3": BlendMode(slice_blend, dim=3, flatten=False),
    "slice_d1_flip": BlendMode(
        slice_blend,
        dim=1,
        flatten=False,
        flip_a=True,
        flip_b=True,
        flip_out=True,
    ),
    "slice_d2_flip": BlendMode(
        slice_blend,
        dim=2,
        flatten=False,
        flip_a=True,
        flip_b=True,
        flip_out=True,
    ),
    "slice_d3_flip": BlendMode(
        slice_blend,
        dim=3,
        flatten=False,
        flip_a=True,
        flip_b=True,
        flip_out=True,
    ),
    "slicesmooth_d1": BlendMode(slice_blend_smooth, dim=1, flatten=False),
    "slicesmooth_d2": BlendMode(slice_blend_smooth, dim=2, flatten=False),
    "slicesmooth_d3": BlendMode(slice_blend_smooth, dim=3, flatten=False),
    "loplerp_a098": BlendMode(lop_lerp, a_ratio=0.98),
    "loplerp_a101": BlendMode(lop_lerp, a_ratio=1.01),
    "loplerp_a102": BlendMode(lop_lerp, a_ratio=1.02),
    "loplerp_a105": BlendMode(lop_lerp, a_ratio=1.05),
    "cosinesimilarity": BlendMode(
        cosine_similarity_blend,
        backend=CosineSimilarityBlend._DEFAULT_BACKEND,
    ),
    "cosinesimilarity_flat": BlendMode(
        cosine_similarity_blend_flat,
        start_dim=1,
        end_dim=-1,
        backend=CosineSimilarityBlend._DEFAULT_BACKEND,
    ),
    "cosinesimilarity_flat_spatdims": BlendMode(
        cosine_similarity_blend_flat,
        start_dim=-2,
        end_dim=-1,
        backend=CosineSimilarityBlend._DEFAULT_BACKEND,
    ),
    "cosinesimilarity_avg_spatdims": BlendMode(
        cosine_similarity_blend_avg,
        dims=(-1, -2),
        backend=CosineSimilarityBlend._DEFAULT_BACKEND,
    ),
    "hybrid_lerp_cosinesimilarity": BlendMode(
        blend_blend,
        blend_mode_a="lerp",
        blend_mode_b="cosinesimilarity_flat_spatdims",
        blend_mode_blend="lerp",
        blend_blend=0.5,
    ),
    "slerp": BlendMode(altslerp),
    "slerp_comfy": BlendMode(altslerp, alt_mode=1),
    "ortho": BlendMode(ortho_blend),
    "ortho_rescaled": BlendMode(ortho_blend, rescale_limit=2.0),
    "ortho_rescaled_lerpish": BlendMode(
        ortho_blend,
        rescale_limit=2.0,
        rescale_result_blend_mode="lerp",
        rescale_result_mode="blend",
    ),
    "ortho_lerp": BlendMode(ortho_blend, blend_mode="lerp"),
    "ortho_dyn_lerp": BlendMode(
        ortho_blend,
        blend_mode="lerp",
        rescale_result_mode="blend",
        rescale_limit=4.0,
        dyn_ortho_mode=True,
    ),
    "ortho_dyn_lerp_inverted": BlendMode(
        ortho_blend,
        blend_mode="lerp",
        rescale_result_mode="blend",
        rescale_limit=2.0,
        dyn_ortho_mode=True,
        rev=True,
        invert_scale=1.0,
    ),
    "ortho_lerp_rescaled": BlendMode(
        ortho_blend,
        blend_mode="lerp",
        rescale_result_mode="blend",
        rescale_limit=2.0,
    ),
    "ortho_cfg": BlendMode(
        lambda a, b, t, **kwargs: ortho_blend(b, a - b, t, **kwargs),
    ),
    "ortho_cfg_base_a": BlendMode(
        lambda a, b, t, **kwargs: ortho_blend(a, a - b, t, **kwargs),
    ),
    "ortho_cfg_new": BlendMode(ortho_cfg_new),
    "ortho_cfg_new_base_a": BlendMode(
        lambda a, b, t, **kwargs: ortho_cfg_new(a, a + (a - b), t, **kwargs),
    ),
    "symmetric_ortho": BlendMode(symmetric_ortho_blend),
    "symmetric_ortho_rescaled": BlendMode(symmetric_ortho_blend, rescale_limit=2.0),
    "contrastive_ortho_cfg": BlendMode(
        lambda a, b, t, **kwargs: contrastive_ortho_cfg_base_a(b, a, t, **kwargs),
    ),
    "contrastive_ortho_cfg_base_a": BlendMode(contrastive_ortho_cfg_base_a),
    # These next two probably aren't actually useful.
    "symmetric_ortho_cfg": BlendMode(
        lambda a, b, t, **kwargs: symmetric_ortho_blend(b, a - b, t, **kwargs),
        visible=False,
    ),
    "symmetric_ortho_cfg_base_a": BlendMode(
        lambda a, b, t, **kwargs: symmetric_ortho_blend(a, a - b, t, **kwargs),
        visible=False,
    ),
    "sp_circular_interpolation": BlendMode(sp_circular_interpolation),
    "chain": BlendMode(chain_blend, visible=False),
    "pct_limited_025": BlendMode(partial(pct_limit_blend, diff_limit=0.25)),
    "moment_aligned": BlendMode(moment_aligned_blend),
    "magnitude_interpolation_lerpsign": BlendMode(
        partial(
            log_power_interpolation,
            sign_mode="blend",
            abs_inputs=True,
            power=None,
            log_power=None,
        ),
    ),
    "rms_interpolation_lerpsign": BlendMode(
        partial(log_power_interpolation, sign_mode="blend", log_power=None),
    ),
    "log1p_interpolation_lerpsign": BlendMode(
        partial(log_power_interpolation, sign_mode="blend", power=None),
    ),
    "rms_extrapolation": BlendMode(rms_extrapolation),
    "rms_extrapolation_mid": BlendMode(
        partial(
            rms_extrapolation,
            reference_mode="mid",
        ),
    ),
    "log_power_interpolation": BlendMode(log_power_interpolation),
    "log_power_interpolation_signed": BlendMode(
        partial(
            log_power_interpolation,
            blend_sign_a=True,
            blend_sign_b=True,
            sign_mode="leave",
        ),
    ),
    "pythagorean_lerp": BlendMode(pythagorean_lerp),
    "orbit": BlendMode(orbit_blend),
    "magnitude_direction_blend": BlendMode(magnitude_direction_blend),
}
