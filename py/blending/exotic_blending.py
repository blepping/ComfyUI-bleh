import math
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any, NamedTuple

import torch
import torch.nn.functional as nnf

from .. import wavelet_functions as wavef
from ..tensor_manipulation.easing import EaseFunction, Easing
from ..tensor_manipulation.quantile import MatchDistroQuantiles
from ..tensor_manipulation.util import (
    NormResult,
    force_gaussian_distribution,
    match_distribution,
    matrix_log,
    robust_scale_match,
)
from ..utils import get_eps, pass_kwargs
from .base import BlendMode
from .blending import get_blend_function


class WaveletBlend:
    wavelet: wavef.Wavelet | None = None
    use_float64: bool = False

    def __init__(
        self,
        *,
        device: str | torch.device | None = None,
        use_float64: bool = False,
        **kwargs: Any,
    ):
        self.device = device
        self.wavelet_kwargs = kwargs
        self.use_float64 = use_float64

    def get_wavelet(self, *, device: str | torch.device | None = None) -> wavef.Wavelet:
        if self.wavelet is None:
            self.wavelet = wavef.Wavelet(
                device=device if device is not None else self.device,
                **self.wavelet_kwargs,
            ).to(dtype=torch.float64 if self.use_float64 else torch.float32)
            self.device = device
            return self.wavelet
        if device is not None and self.wavelet.device != device:
            self.wavelet = self.wavelet.to(device=device)
            self.device = device
        return self.wavelet

    @staticmethod
    def maybe_offset(
        yl: torch.Tensor,
        yh: Sequence[torch.Tensor],
        offset_yl: float | torch.Tensor | None,
        offset_yh: float | Sequence[float | Sequence[float]] | None,
        *,
        in_place: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        if offset_yl in {None, 1.0} and offset_yh in {None, 1.0}:
            return (yl, tuple(yh))
        return wavef.wavelet_scaling(
            yl,
            yh,
            yl_scale=offset_yl if offset_yl is not None else 1.0,
            yh_scales=offset_yh,
            in_place=in_place,
        )

    def wavelet_blend(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        t: float | torch.Tensor,
        *,
        blend_mode_yl: str | Callable = torch.lerp,
        blend_mode_yh: str | Callable | None = None,
        a_offset_yl: float | torch.Tensor | None = None,
        a_offset_yh: float | Sequence[float | Sequence[float]] | None = None,
        b_offset_yl: float | torch.Tensor | None = None,
        b_offset_yh: float | Sequence[float | Sequence[float]] | None = None,
        out_offset_yl: float | torch.Tensor | None = None,
        out_offset_yh: float | Sequence[float | Sequence[float]] | None = None,
        blend_yl_offset: float = 1.0,
        blend_yh_offset: float | torch.Tensor = 1.0,
        two_step_inverse: bool = False,
        in_place_offset: bool = True,
    ) -> torch.Tensor:
        blend_mode_yl = get_blend_function(blend_mode_yl)
        blend_mode_yh = get_blend_function(blend_mode_yh)
        wavelet = self.get_wavelet(device=a.device)
        dtype = a.dtype
        if a.ndim != b.ndim:
            raise ValueError(
                f"Tensor a ndim ({a.ndim}) must match tensor b ndim ({b.ndim})"
            )
        orig_shape = a.shape
        # FIXME: This reshaping logic is almost certainly not reliable.
        if a.ndim > 4:
            a = a.reshape(a.shape[0], -1, *a.shape[-2:])
        if b.ndim > 4:
            b = a.reshape(b.shape[0], -1, *b.shape[-2:])
        a = a.to(dtype=torch.float64 if self.use_float64 else torch.float32)
        b = b.to(a)
        t = a.new_tensor(t) if not isinstance(t, torch.Tensor) else t.to(a)
        if t.ndim > 4:
            t = a.reshape(t.shape[0], -1, *t.shape[-2:])
        aw_l, aw_h = self.maybe_offset(
            *wavelet.forward(a),
            a_offset_yl,
            a_offset_yh,
            in_place=in_place_offset,
        )
        bw_l, bw_h = self.maybe_offset(
            *wavelet.forward(b),
            b_offset_yl,
            b_offset_yh,
            in_place=in_place_offset,
        )
        blend_yl_offset = t if blend_yl_offset == 1 else t * blend_yl_offset
        blend_yh_offset = t if blend_yh_offset == 1 else t * blend_yh_offset
        outw_l, outw_h = self.maybe_offset(
            *wavef.wavelet_blend(
                (aw_l, aw_h),
                (bw_l, bw_h),
                yl_factor=blend_yl_offset,
                yh_factor=blend_yh_offset,
                blend_function=blend_mode_yl,
                yh_blend_function=blend_mode_yh,
            ),
            offset_yl=out_offset_yl,
            offset_yh=out_offset_yh,
            in_place=in_place_offset,
        )
        result = wavelet.inverse(outw_l, outw_h, two_step_inverse=two_step_inverse)
        result = result[tuple(slice(None, dsize) for dsize in a.shape)]
        return result.to(dtype=dtype).reshape(orig_shape)


WAVELET_BLEND_CACHE: dict[frozenset[tuple[str, Any]], WaveletBlend] = {}


def wavelet_blend(
    a: torch.Tensor,
    b: torch.Tensor,
    t: float | torch.Tensor,
    *,
    blend_mode_yl: str | Callable = torch.lerp,
    blend_mode_yh: str | Callable | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    blend_mode_yl = get_blend_function(blend_mode_yl)
    if blend_mode_yh is None:
        blend_mode_yh = blend_mode_yl
    _ = kwargs.pop("device", None)
    wavelet_kwargs = {
        k: kwargs.pop(k)
        for k in (
            "wave",
            "level",
            "mode",
            "use_1d_dwt",
            "use_dtcwt",
            "biort",
            "qshift",
            "inv_wave",
            "inv_mode",
            "inv_biort",
            "inv_qshift",
            "two_step_inverse",
            "use_float64",
        )
        if k in kwargs
    }
    cache_key = frozenset(
        (
            wavelet_kwargs
            | {"blend_mode_yl": blend_mode_yl, "blend_mode_yh": blend_mode_yh}
        ).items(),
    )
    print(f"\nWAVELET BLEND: cache key: {cache_key}")
    wb = WAVELET_BLEND_CACHE.get(cache_key)
    if wb is None:
        wb = WaveletBlend(device=a.device, **wavelet_kwargs)
        WAVELET_BLEND_CACHE[cache_key] = wb
    return wb.wavelet_blend(
        a,
        b,
        t,
        blend_mode_yl=blend_mode_yl,
        blend_mode_yh=blend_mode_yh,
        **kwargs,
    )


class TieredBlendWrapper:
    def __init__(
        self,
        blend_function: Callable,
        *,
        tiers: int = 16,
        start_dim: int = 1,
        end_dim: int = -1,
        descending: bool = True,
        abs_mode: bool = False,
        # a, b, add, sub, lerp (50% LERP)
        sort_target: str = "a",
        pad_value: float = 0.0,
    ):
        """Wraps any blending function to operate on 'Probability Tiers'.

        :param blend_function: Callable with signature (a, b, blend_ratio)
        :param tiers: Number of fake 'channels' or tiers to divide the data into.
        :param start_dim: The first dimension to flatten.
        :param end_dim: The last dimension to flatten.
        :param descending: Sort highest-to-lowest (True) or lowest-to-highest (False).
        :param pad_value: Value to pad with if the flattened size isn't divisible by tiers.
                          (For logits, -math.inf might be better, but 0.0 is safe for latents).
        """
        self.blend_function = blend_function
        self.tiers = tiers
        self.start_dim = start_dim
        self.end_dim = end_dim
        self.descending = descending
        self.abs_mode = abs_mode
        self.sort_target = sort_target
        self.pad_value = pad_value

    def get_target(self, a_flat: torch.Tensor, b_flat: torch.Tensor) -> torch.Tensor:
        starget = self.sort_target
        if starget == "a":
            return a_flat
        if starget == "b":
            return b_flat
        if starget == "add":
            return a_flat + b_flat
        if starget == "sub":
            return a_flat - b_flat
        if starget == "lerp":
            return a_flat.lerp(b_flat, 0.5)
        raise ValueError("Invalid sort target")

    def __call__(
        self,
        a: torch.Tensor,
        b: torch.Tensor | float,
        t: torch.Tensor | float,
        **kwargs: Any,
    ) -> torch.Tensor:
        if self.tiers < 1:
            return self.blend_function(a, b, t, **kwargs)

        orig_shape = a.shape

        start_dim, end_dim = (
            d if d >= 0 else a.ndim + d for d in (self.start_dim, self.end_dim)
        )
        if any(d < 0 or d > a.ndim for d in (start_dim, end_dim)):
            raise ValueError("Dimension out of range")

        b = (
            b.broadcast_to(orig_shape)
            if isinstance(b, torch.Tensor)
            else torch.full_like(a, fill_value=b)
        )

        a_flat = a.flatten(start_dim=start_dim, end_dim=end_dim)
        b_flat = b.flatten(start_dim=start_dim, end_dim=end_dim)

        t_is_tensor = isinstance(t, torch.Tensor) and t.numel() > 1
        if t_is_tensor:
            t_flat = t.broadcast_to(orig_shape).flatten(
                start_dim=start_dim,
                end_dim=end_dim,
            )
        else:
            t_flat = t

        a_flat = a_flat.transpose(start_dim, -1)
        b_flat = b_flat.transpose(start_dim, -1)
        if t_is_tensor:
            t_flat = t_flat.transpose(start_dim, -1)

        length = a_flat.shape[-1]

        target = self.get_target(a_flat, b_flat)
        if self.abs_mode:
            target = target.abs()

        target_vals, indices = torch.sort(target, dim=-1, descending=self.descending)
        del target
        if not self.abs_mode and self.sort_target == "a":
            a_vals = target_vals
        else:
            del target_vals
            a_vals = torch.gather(a_flat, dim=-1, index=indices)
        b_vals = torch.gather(b_flat, dim=-1, index=indices)
        if t_is_tensor:
            t_vals = torch.gather(t_flat, dim=-1, index=indices)

        # PAD (If length is not divisible by tiers)
        pad_len = (self.tiers - (length % self.tiers)) % self.tiers
        if pad_len > 0:
            a_vals = nnf.pad(a_vals, (0, pad_len), value=self.pad_value)
            b_vals = nnf.pad(b_vals, (0, pad_len), value=self.pad_value)
            if t_is_tensor:
                t_vals = nnf.pad(t_vals, (0, pad_len), value=self.pad_value)

        # Reshape into tiers (e.g., [..., length] -> [..., tiers, features])
        new_shape = (*a_vals.shape[:-1], self.tiers, -1)
        a_tiered = a_vals.reshape(new_shape)
        b_tiered = b_vals.reshape(new_shape)
        effective_t = t_vals.reshape(new_shape) if t_is_tensor else t

        blended_tiered = self.blend_function(a_tiered, b_tiered, effective_t, **kwargs)

        blended_flat = blended_tiered.reshape(a_vals.shape)

        if pad_len > 0:
            blended_flat = blended_flat[..., :-pad_len]

        # Scatter back to original element positions
        result_flat = torch.empty_like(blended_flat)
        result_flat.scatter_(dim=-1, index=indices, src=blended_flat)

        return result_flat.transpose(start_dim, -1).reshape(orig_shape)


def tiered_blend(
    a: torch.Tensor,
    b: torch.Tensor,
    t: torch.Tensor | float,
    *,
    tiers_blend_mode: str | Callable = "lerp",
    tiers_blend_kwargs: dict | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    tiers_blend_mode = get_blend_function(tiers_blend_mode)
    tw_kwargs_map = {
        "tiers": "tiers",
        "tiers_start_dim": "start_dim",
        "tiers_end_dim": "end_dim",
        "tiers_descending": "descending",
        "tiers_abs_mode": "abs_mode",
        "tiers_sort_target": "sort_target",
        "tiers_pad_value": "pad_value",
    }
    tw_kwargs = {tk: kwargs.pop(k) for k, tk in tw_kwargs_map.items() if k in kwargs}
    wrapped_blend_function = TieredBlendWrapper(tiers_blend_mode, **tw_kwargs)
    if tiers_blend_kwargs is not None:
        kwargs = kwargs | tiers_blend_kwargs
    return wrapped_blend_function(a, b, t, **pass_kwargs(kwargs))


# Suitable for blending coordinate spaces like the Vh component of SVD, covariance, etc.
# Something like 0.5 is similar to LERP.
# Values above 1 should be similar to CFG, but for for coordinate spaces.
def geodesic_square_matrix(
    a: torch.Tensor,
    b: torch.Tensor,
    t: torch.Tensor | float,
    *,
    use_pinv: bool = True,
    # Allow non square matrices (but only operate on the square subset)
    lax: bool = True,
) -> torch.Tensor:
    if a.shape != b.shape:
        errstr = f"Input shape mismatch, A {a.shape} != B {b.shape}"
        raise ValueError(errstr)
    if a.ndim == 2:
        x, y = a.shape
    elif a.ndim == 3:
        x, y = a.shape[1:]
    else:
        x = y = None
    if not (x and y) or (not lax and x != y):
        raise ValueError(
            "geodesic_square_matrix only supports square matrices (batch dimension optional)",
        )
    a_orig = a
    if x != y:
        minsz = min(x, y)
        a = a[..., :minsz, :minsz]
        b = b[..., :minsz, :minsz]
    inv_op = torch.linalg.pinv if use_pinv else torch.linalg.inv
    mlg = matrix_log(b @ inv_op(a))
    velocity = torch.linalg.matrix_exp(
        mlg * (t.to(dtype=mlg.dtype) if isinstance(t, torch.Tensor) else t),
    )
    result = (velocity @ a.to(velocity.dtype)).to(dtype=a.dtype)
    if x == y:
        return result
    a_orig = a_orig.clone()
    a_orig[..., :minsz, :minsz] = result
    return a_orig


def ease_blend(
    a: torch.Tensor,
    b: torch.Tensor,
    t: float | torch.Tensor,
    *,
    blend_mode: str | Callable = torch.lerp,
    # --- Stage 1: Pre-Blend Options ---
    # One of: None, "a", "b", "both"
    pre_ease_target: str | None = None,
    # When enabled, implies pre_ease_target=both and norm_magnitude_mode.
    # Turning this on does the blend on eased -1..1 values unless blend_eased_abs is set.
    blend_eased: bool = False,
    # When enabled with blend_eased, the original signs won't be restored before blending.
    blend_eased_abs: bool = False,
    # --- Stage 2 & 3: Diff Easing Options ---
    # One of: "none", "diff_a" (modulate update from a), "diff_b" (modulate update from b)
    diff_ease_target: str = "diff_a",
    # --- General Configuration ---
    norm_dim: int | tuple[int, ...] | None = None,
    # magnitude (zero-preserving) if set otherwise minmax mode.
    pre_norm_magnitude_mode: bool = False,
    diff_norm_magnitude_mode: bool = False,
    blend_norm_magnitude_mode: bool = False,
    # Only used when blend_eased is enabled.
    norm_blend_scale: float = 1.0,
    norm_blend_power: float = 1.0,
    # When blend_eased is enabled, defers the rescale until after diff easing when enabled.
    # Or if norm_blend_scale_mode is set to skip, the output never gets rescaled.
    deferred_rescale: bool = False,
    # One of: multiply, add, replace, skip
    # When set to skip, the scale is NOT restored after blending.
    # Otherwise if not set to use replace controls an adjustment to the input blend ratio.
    norm_blend_scale_mode: str = "multiply",
    # Used for restoring the scale when blend_eased is enabled. Falls back to blend_mode if unset.
    norm_blend_mode: str | Callable | None = None,
    pre_ease_mode: str | EaseFunction = "smoothstep",
    # When set implies using the step ease mode with the specified transition point.
    pre_ease_step_threshold: float | None = None,
    # Inverts the quantile progress. Not recommended.
    pre_ease_invert: bool = False,
    # Mutually exclusive with setting ease_step_threshold.
    pre_ease_margin: float | None = None,
    # Only used when ease_margin is set. Controls whether the margin is at end of the
    # range or middle.
    pre_ease_end_margin: bool = True,
    # Only used when step threshold is unset and a poly smooth(er,est)step mode is specified.
    pre_ease_poly_smoothstep_power: float | None = None,
    pre_ease_scale_min: float = 0.5,
    pre_ease_scale_max: float = 1.5,
    pre_ease_scale_clamp: bool = True,
    # Clamps the ease output to ensure it stays in the 0..1 range.
    pre_ease_clamp: bool = True,
    # When enabled returns the ease mask instead of the eased result.
    diff_ease_return_mask: bool = False,
    diff_ease_mode: str | EaseFunction = "smoothstep",
    diff_ease_step_threshold: float | None = None,
    diff_ease_invert: bool = False,
    diff_ease_margin: float | None = None,
    diff_ease_end_margin: bool = True,
    diff_ease_poly_smoothstep_power: float | None = None,
    diff_ease_scale_min: float = 0.5,
    diff_ease_scale_max: float = 1.5,
    diff_ease_scale_clamp: bool = True,
    diff_ease_clamp: bool = True,
    # Only has an effect when blend_eased mode is set (enabling blend easing).
    # When disabled, leaves the eased blended rather than restoring the scale.
    blend_ease_leave: bool = False,
    # If enabled and blend_ease_leave applies, skips restoring the sign too.
    blend_ease_leave_abs: bool = False,
    blend_ease_mode: str | EaseFunction | None = None,
    blend_ease_step_threshold: float | None = None,
    blend_ease_invert: bool = False,
    blend_ease_margin: float | None = None,
    blend_ease_end_margin: bool = True,
    blend_ease_poly_smoothstep_power: float | None = None,
    blend_ease_scale_min: float = 0.5,
    blend_ease_scale_max: float = 1.5,
    blend_ease_scale_clamp: bool = True,
    blend_ease_clamp: bool = True,
    eps: float | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    kwargs = pass_kwargs(kwargs)
    blend_function = get_blend_function(blend_mode)
    norm_blend_function = (
        None
        if not blend_eased or norm_blend_scale_mode == "skip"
        else (
            blend_function
            if norm_blend_mode is None
            else get_blend_function(norm_blend_mode)
        )
    )
    if not isinstance(t, torch.Tensor):
        t = a.new_tensor(t)
    if blend_eased:
        pre_ease_target = "both"
    else:
        deferred_rescale = False

    # -------------------------------------------------------------
    # Stage 1: Pre-Blend Easing (Shape inputs before blending)
    # -------------------------------------------------------------
    if pre_ease_target in ("a", "b", "both"):
        input_easer = (
            Easing.get_ease_function(
                mode=pre_ease_mode,
                margin=pre_ease_margin,
                end_margin=pre_ease_end_margin,
                step_threshold=pre_ease_step_threshold,
                smoothstep_power=pre_ease_poly_smoothstep_power,
                invert=pre_ease_invert,
                scale_min=pre_ease_scale_min,
                scale_max=pre_ease_scale_max,
                scale_clamp=pre_ease_scale_clamp,
                clamp=pre_ease_clamp,
            )
            if not callable(pre_ease_mode)
            else pre_ease_mode
        )
        a_easer = None if pre_ease_target == "b" else input_easer
        b_easer = None if pre_ease_target == "a" else input_easer
    else:
        a_easer = b_easer = None

    if diff_ease_target != "none":
        diff_easer = (
            Easing.get_ease_function(
                mode=diff_ease_mode,
                margin=diff_ease_margin,
                end_margin=diff_ease_end_margin,
                step_threshold=diff_ease_step_threshold,
                smoothstep_power=diff_ease_poly_smoothstep_power,
                invert=diff_ease_invert,
                scale_min=diff_ease_scale_min,
                scale_max=diff_ease_scale_max,
                scale_clamp=diff_ease_scale_clamp,
                clamp=diff_ease_clamp,
            )
            if not callable(diff_ease_mode)
            else diff_ease_mode
        )
    else:
        diff_easer = None

    if blend_ease_mode is not None:
        blend_easer = (
            Easing.get_ease_function(
                mode=blend_ease_mode,
                margin=blend_ease_margin,
                end_margin=blend_ease_end_margin,
                step_threshold=blend_ease_step_threshold,
                smoothstep_power=blend_ease_poly_smoothstep_power,
                invert=blend_ease_invert,
                scale_min=blend_ease_scale_min,
                scale_max=blend_ease_scale_max,
                scale_clamp=blend_ease_scale_clamp,
                clamp=blend_ease_clamp,
            )
            if not callable(blend_ease_mode)
            else blend_ease_mode
        )
    else:
        blend_easer = None

    # print(
    #     f"\nEasers: a={a_easer}, b={b_easer}, diff={diff_easer}, blend={blend_easer}",
    # )

    a_norm, b_norm = (
        NormResult.normalize(
            target_in,
            dim=norm_dim,
            magnitude_mode=pre_norm_magnitude_mode,
            eps=eps,
        )
        if blend_eased or easer
        else None
        for target_in, easer in ((a, a_easer), (b, b_easer))
    )
    # print(f"Norms: a={bool(a_norm)}, b={(b_norm)}")
    # Norm pass
    a_in, b_in = (
        target_in if nr is None else nr.tensor
        for target_in, nr in ((a, a_norm), (b, b_norm))
    )
    # Ease pass
    a_in, b_in = (
        target_in if easer is None else easer(target_in)
        for target_in, easer in ((a_in, a_easer), (b_in, b_easer))
    )

    if not blend_eased:
        # Restore scales for normalized/eased inputs.
        a_in, b_in = (
            target_in
            if nr is None or target_in is orig_target
            else nr(target_in, ref=orig_target, in_place=True)
            for orig_target, target_in, nr in ((a, a_in, a_norm), (b, b_in, b_norm))
        )
    elif not blend_eased_abs:
        # Guaranteed to have norms here and a_in, b_in will be norm.tensor which we can mutate
        a_in = a_in.copysign_(a)
        b_in = b_in.copysign_(b)

    # -------------------------------------------------------------
    # Stage 2: Core Blend Pass
    # -------------------------------------------------------------
    orig_blended = blended = blend_function(a_in, b_in, t, **kwargs)

    if norm_blend_function is not None:
        if norm_blend_scale_mode == "replace":
            norm_t = t.new_tensor(norm_blend_scale)
        elif norm_blend_scale_mode == "multiply":
            norm_t = t
            if norm_blend_scale != 1:
                norm_t = norm_t * norm_blend_scale
        elif norm_blend_scale_mode == "add":
            norm_t = t
            if norm_blend_scale != 0:
                norm_t = norm_t + norm_blend_scale
        else:
            raise ValueError("Bad norm_blend_scale_mode")
        if norm_blend_power != 1:
            norm_t = (norm_t.pow if norm_t is t else norm_t.pow_)(norm_blend_power)
        mixed_norm = norm_blend_function(a_norm.scaler, b_norm.scaler, norm_t, **kwargs)
    else:
        mixed_norm = None

    if blend_easer is not None:
        blended_norm = NormResult.normalize(
            blended,
            dim=norm_dim,
            magnitude_mode=blend_norm_magnitude_mode,
            eps=eps,
        )
        blended = blend_easer(blended_norm.tensor)
        if not blend_ease_leave:
            blended *= orig_blended
        elif not blend_ease_leave_abs:
            blended = blended.copysign_(orig_blended)

    if mixed_norm is not None and (diff_easer is None or not deferred_rescale):
        blended *= mixed_norm
        mixed_norm = None

    # -------------------------------------------------------------
    # Stage 3: Difference / Residual Easing
    # -------------------------------------------------------------
    if not diff_easer:
        return blended
    #
    #     print(
    #         f"Diff easing. deferred={deferred_rescale}, have mixed norm={mixed_norm is not None}",
    #     )
    if deferred_rescale or mixed_norm is not None:
        base_a, base_b = a_in, b_in
    else:
        base_a, base_b = a, b

    # Resolve base and update vector
    if diff_ease_target == "diff_a":
        base = base_a
    elif diff_ease_target == "diff_b":
        base = base_b
    else:
        errstr = f"Unknown diff_ease_target: {diff_ease_target}"
        raise ValueError(errstr)
    delta = blended.sub_(base)

    # Normalize the delta amplitude into [0, 1]
    nr_delta = NormResult.normalize(
        delta,
        dim=norm_dim,
        magnitude_mode=diff_norm_magnitude_mode,
        eps=eps,
    )

    # Evaluate ease curve: produces a [0, 1] modulation mask
    ease_mask = diff_easer(nr_delta.tensor)
    if diff_ease_return_mask:
        return ease_mask

    # Apply the shaped delta to the base
    # Result = base + (ease_mask * delta)
    result = delta.mul_(ease_mask).add_(base)
    if mixed_norm is not None:
        result *= mixed_norm
    return result


def fft_blend(
    a: torch.Tensor,
    b: torch.Tensor,
    t: torch.Tensor | float,
    *,
    fft_dims: Sequence[int] = (-2, -1),
    avg_t_frequency_dims: bool = True,
    a_phase_offset: float = 0.0,
    a_magnitude_multiplier: float = 1.0,
    a_magnitude_power: float = 0.0,
    b_phase_offset: float = 0.0,
    b_magnitude_multiplier: float = 1.0,
    b_magnitude_power: float = 0.0,
    blended_phase_offset: float = 0.0,
    blended_magnitude_multiplier: float = 1.0,
    blended_magnitude_power: float = 0.0,
    phase_blend_mode: str | Callable = "sp_circular_interpolation",
    phase_blend_kwargs: dict | None = None,
    phase_blend_multiplier: float = 1.0,
    phase_blend_offset: float = 0.0,
    magnitude_blend_mode: str | Callable = torch.lerp,
    magnitude_blend_kwargs: dict | None = None,
    magnitude_blend_multiplier: float = 1.0,
    magnitude_blend_offset: float = 0.0,
    magnitude_eps: float = 1e-08,
    **kwargs: Any,
) -> torch.Tensor:
    fft_dims = tuple(fft_dims)
    if a.ndim < 3:
        raise ValueError("fft blend can only handle tensors with 3+ dimensions.")
    kwargs = pass_kwargs(kwargs)
    p_blend = get_blend_function(phase_blend_mode)
    m_blend = get_blend_function(magnitude_blend_mode)
    a_f = torch.fft.rfftn(a, dim=fft_dims)
    a_phase = torch.atan2(a_f.imag, a_f.real)
    a_mag = a_f.abs()
    if a_phase_offset != 0.0:
        a_phase += a_phase_offset
    if a_magnitude_multiplier != 1.0:
        a_mag *= a_magnitude_multiplier
    if a_magnitude_power != 0.0:
        a_mag = a_mag.add_(magnitude_eps).pow_(a_magnitude_power)
    b_f = torch.fft.rfftn(b, dim=fft_dims)
    b_phase = torch.atan2(b_f.imag, b_f.real)
    b_mag = b_f.abs()
    if b_phase_offset != 0.0:
        b_phase += b_phase_offset
    if b_magnitude_multiplier != 1.0:
        b_mag *= b_magnitude_multiplier
    if b_magnitude_power != 0.0:
        b_mag = b_mag.add_(magnitude_eps).pow_(b_magnitude_power)
    if not isinstance(t, torch.Tensor):
        t = a.new_tensor(t)
    elif t.ndim > 1:
        # FIXME: This probably doesn't work.
        t = t.broadcast_to(a_f.shape)
        if avg_t_frequency_dims:
            t = t.mean(dim=fft_dims, keepdim=True)
    magnitude_blend_kwargs = kwargs | (
        magnitude_blend_kwargs if magnitude_blend_kwargs is not None else {}
    )
    phase_blend_kwargs = kwargs | (
        phase_blend_kwargs if phase_blend_kwargs is not None else {}
    )
    t_mag = t if magnitude_blend_multiplier == 1.0 else t * magnitude_blend_multiplier
    if magnitude_blend_offset != 0.0:
        t_mag = magnitude_blend_offset + t_mag
    t_phase = t if phase_blend_multiplier == 1.0 else t * phase_blend_multiplier
    if phase_blend_offset != 0.0:
        t_phase = phase_blend_offset + t_phase
    blended_mag = m_blend(a_mag, b_mag, t_mag, **magnitude_blend_kwargs).abs()
    blended_phase = p_blend(a_phase, b_phase, t_phase, **phase_blend_kwargs)
    if blended_phase_offset != 0.0:
        blended_phase += blended_phase_offset
    if blended_magnitude_multiplier != 1.0:
        blended_mag *= blended_magnitude_multiplier
    if blended_magnitude_power != 0.0:
        blended_mag = blended_mag.add_(magnitude_eps).pow_(blended_magnitude_power)
    return torch.fft.irfftn(
        torch.polar(blended_mag, blended_phase),
        s=tuple(a.shape[d] for d in fft_dims),
        dim=fft_dims,
    )


class DecompBlend:
    @staticmethod
    def decomp(
        t: torch.Tensor,
        *,
        mode: str = "svd",
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if t.ndim > 3:
            raise ValueError(
                "Can only handle batched or unbatched matrices (2 or 3 dimensions)",
            )
        if mode == "svd":
            return torch.linalg.svd(t, full_matrices=False)
        if mode == "svd_lowrank":
            q = kwargs.pop("q", None)
            u, s, v = torch.svd_lowrank(
                t,
                q=q if q is not None else t.shape[-1],
                **kwargs,
            )
            return u, s, v.mT
        if mode == "qr":
            u, r_mat = torch.linalg.qr(t)
            s = r_mat.diagonal(dim1=-2, dim2=-1)
            vh = (1.0 / s).masked_fill_(s == 0.0, 1.0 / 1e-08).unsqueeze(-1) * r_mat
            return u, s, vh
        raise ValueError("Bad decomp mode")

    @staticmethod
    def align(
        left: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        right: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        align_mode: str = "joint",
        invert: bool = False,
        eps: float = 1e-06,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        align_mode = align_mode.strip().lower()
        if align_mode not in {"u", "v", "vh", "joint"}:
            raise ValueError("Align mode must be one of u, v[h], or joint")
        align_mode = align_mode[0]

        ul, sl, vl = left
        ur, sr, vr = right

        def get_sim(t_right: torch.Tensor, t_left: torch.Tensor) -> torch.Tensor:
            norm_right, norm_left = (
                torch.linalg.vector_norm(t, dim=-2, keepdim=True).clamp_min_(eps)
                for t in (t_right, t_left)
            )
            return (t_right / norm_right).mT @ (t_left / norm_left)

        sim_u = get_sim(ur, ul) if align_mode in "uj" else None
        sim_vh = get_sim(vr.mT, vl.mT) if align_mode in "vj" else None
        sim = (
            sim_u * sim_vh
            if align_mode == "j"
            else (sim_u if sim_u is not None else sim_vh)
        )

        match_idx = (sim.abs().argmin if invert else sim.abs().argmax)(dim=-1)
        signs = (
            (sim if align_mode != "j" else sim_u)
            .gather(
                dim=-1,
                index=match_idx.unsqueeze(-1),
            )
            .sign_()
        )
        return (
            ul.gather(
                dim=-1,
                index=match_idx.unsqueeze(-2).expand(*ul.shape[:-1], sr.shape[-1]),
            )
            * signs.mT,
            sl.gather(dim=-1, index=match_idx),
            vl.gather(
                dim=-2,
                index=match_idx.unsqueeze(-1).expand(
                    *vl.shape[:-2],
                    sr.shape[-1],
                    vl.shape[-1],
                ),
            )
            * signs,
        )

    @staticmethod
    def get_size_with_offset(
        *,
        rank: int,
        size: float,
        offset: float = -1,
    ) -> tuple[int, int]:
        size = int(size) if abs(size) >= 1.0 else math.ceil(size * rank)
        if size < 0:
            size = rank + size
        elif size == 0:
            size = rank
        offset = int(offset) if abs(offset) >= 1.0 else math.ceil(offset * rank)
        if offset < 0:
            offset = rank + offset
        size = max(0, min(rank, size))
        offset = min(rank - size, max(0, offset))
        return (size, offset)

    @classmethod
    def rank_slice_blend(
        cls,
        a: torch.Tensor,
        b: torch.Tensor,
        # Negative values count from the end. Values > -1.0, < 1.0 are interpreted
        # as percentage of ranks. Values outside of that range are truncated and treated
        # as absolute rank indexes. Offsets are specified the same way.
        t: float | torch.Tensor,
        *,
        feature_dim: int = 1,
        # You will always get the exact size you specify and the offset will be adjusted
        # if there isn't enough space.
        rank_offset: float = -1.0,
        decomp_mode: str = "svd",
        align_mode: str = "joint",
        align_invert: bool = False,
        blend_components: str = "usv",
        n_iter: int = 6,
        q: int | None = None,
    ) -> torch.Tensor:
        if a.ndim < 2 or b.ndim < 2:
            raise ValueError("Can only only handle 2+ dimensional tensors")
        t = t.mean().detach().cpu().item() if isinstance(t, torch.Tensor) else float(t)

        a = a.movedim(feature_dim, -1)
        flat_start_dim = 1 if a.ndim > 2 else 0
        adj_shape = a.shape
        a = a.flatten(start_dim=flat_start_dim, end_dim=-2)
        b = b.movedim(feature_dim, -1).flatten(start_dim=flat_start_dim, end_dim=-2)

        dl = cls.decomp(a, mode=decomp_mode, niter=n_iter, q=q)
        dr = cls.decomp(b, mode=decomp_mode, niter=n_iter, q=q)

        size, offset = cls.get_size_with_offset(
            rank=dl[1].shape[-1],
            size=t,
            offset=rank_offset,
        )
        rs = slice(offset, offset + size)

        if (align_mode := align_mode.strip().lower()) in {"joint", "u", "v", "vh"}:
            dl = cls.align(
                dl,
                dr,
                align_mode=align_mode,
                invert=align_invert,
            )
        ((ua, sa, vha), (ub, sb, vhb)) = dl, dr
        blend_components = blend_components.strip().lower()
        if "u" in blend_components:
            ua[..., rs] = ub[..., rs]
        if "s" in blend_components:
            sa[..., rs] = sb[..., rs]
        if "v" in blend_components:
            vha[..., rs, :] = vhb[..., rs, :]
        result = ua @ sa.diag_embed() @ vha
        return result.reshape(adj_shape).movedim(-1, feature_dim).contiguous()

    @staticmethod
    def normalizing_in(
        t: torch.Tensor,
        *,
        centering_strength: float,
        centering_restore_strength: float,
        variance_normalizing: bool,
        aug_scale: float,
        dim: int | Sequence[int],
        orig_features: int,
        in_place: bool = True,
        trim_features: bool = True,
        eps: float = 1e-08,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if not in_place:
            t = t.clone()
        if not isinstance(dim, int):
            dim = tuple(dim)
        mean = (
            t.mean(dim=dim, keepdim=True)
            if centering_strength != 0.0 or centering_restore_strength != 0.0
            else None
        )
        if centering_strength != 0 and mean is not None:
            t -= mean * centering_strength if centering_strength != 1 else mean
        if mean is not None and trim_features:
            mean = mean[..., :orig_features]
        if variance_normalizing:
            std = t.std(dim=dim, keepdim=True).clamp_min_(eps)
            t /= std
            if trim_features:
                std = std[..., :orig_features]
        else:
            std = None
        if aug_scale != 0 and t.shape[-1] > orig_features:
            t[..., orig_features:] *= aug_scale
        return t, mean, std

    @staticmethod
    def normalizing_out(
        t: torch.Tensor,
        *,
        mean: torch.Tensor | None = None,
        std: torch.Tensor | None = None,
        centering_restore_strength: float,
        in_place: bool = True,
    ) -> torch.Tensor:
        if mean is None and std is None:
            return t
        if not in_place:
            t = t.clone()
        t_slices = tuple(slice(None, sz) for sz in t.shape)
        mean, std = (None if temp is None else temp[t_slices] for temp in (mean, std))
        if std is not None:
            t *= std
        if centering_restore_strength != 0 and mean is not None:
            t += (
                mean.mul_(centering_restore_strength)
                if centering_restore_strength != 1
                else mean
            )
        return t

    @classmethod
    def rank_blend(
        cls,
        a: torch.Tensor,
        b: torch.Tensor,
        t: float | torch.Tensor,
        *,
        # Controls whether changes get applied to a or b.
        base_a: bool = True,
        blend_mode: Callable | str = torch.lerp,
        # If None, uses addition (inject) in diff mode or LERP in blend mode.
        result_blend_mode: Callable | str | None = None,
        # One of diff, slice, blend
        blend_strategy: str = "diff",
        # Negative values count from the end. Values > -1.0, < 1.0 are interpreted
        # as percentage of ranks. Values outside of that range are truncated and treated
        # as absolute rank indexes. Offsets are specified the same way.
        # Since the ranks parameter is a size, 0 means all ranks, -2 to means total_ranks - 2, etc.
        ranks: float = 0.5,
        # You will always get the exact size you specify and the offset will be adjusted
        # if there isn't enough space.
        rank_offset: float = -1.0,
        rank_start_scale: float = 1.0,
        rank_end_scale: float = 1.0,
        rank_ramp_power: float = 0.0,
        use_log_rank_scales: bool = False,
        # Rank powers applied immediately after decomposition.
        rank_power_base: float = 1.0,
        # Only applies to slice strategy.
        rank_power_blended: float = 1.0,
        # Components not included here will be transferred from the base.
        # Only applies to slice strategy.
        blended_components: str = "usv",
        # rmula, rmulb, amulb, rroll, rmulroll, rmulrollc
        feature_augmentations: Sequence[str] = ("rmula", "rmulb", "amulb"),
        feature_augmentation_scale: float = 0.0,
        feature_dim: int = 1,
        # Flattening occurs after the feature dim is moved to the end.
        flatten_start_dim: int = 1,
        flatten_end_dim: int = -2,
        decomp_mode: str = "svd",
        centering_strength: float = 0.0,
        centering_restore_strength: float = 0.0,
        result_scale: float = 1.0,
        variance_normalizing: bool = False,
        # Alignment only applies to the slice blend strategy.
        # One of joint, u, vh (or v) or none.
        align_mode: str = "joint",
        align_invert: bool = False,
        align_base: bool = True,
        decomp_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if blend_strategy not in {"diff", "blend", "slice"}:
            raise ValueError("Bad blend_strategy")
        if a.ndim < 2 or b.ndim < 2:
            raise ValueError("Can only only handle 2+ dimensional tensors")
        blend_mode = get_blend_function(blend_mode)
        result_blend_mode = get_blend_function(result_blend_mode)
        if result_blend_mode is None and blend_strategy == "blend":
            result_blend_mode = torch.lerp

        kwargs = pass_kwargs(kwargs)
        feature_augmentations = tuple(feature_augmentations)

        use_aug = feature_augmentations and feature_augmentation_scale != 0
        base = a if base_a else b
        blend_result: torch.Tensor = blend_mode(a, b, t, **kwargs)
        if blend_strategy == "diff":
            blend_result -= base
        blend_result = blend_result.movedim(feature_dim, -1)
        adj_shape = blend_result.shape
        orig_features = adj_shape[-1]
        blend_result = blend_result.flatten(
            start_dim=flatten_start_dim,
            end_dim=flatten_end_dim,
        )
        if use_aug:
            aug_list = [blend_result]
            flat_a = a.movedim(feature_dim, -1).flatten(
                start_dim=flatten_start_dim,
                end_dim=flatten_end_dim,
            )
            flat_b = b.movedim(feature_dim, -1).flatten(
                start_dim=flatten_start_dim,
                end_dim=flatten_end_dim,
            )
            aug = None
            for augtype in feature_augmentations:
                if augtype == "rmula":
                    aug = blend_result * flat_a
                elif augtype == "rmulb":
                    aug = blend_result * flat_b
                elif augtype == "amulb":
                    aug = flat_a * flat_b
                elif augtype == "rroll":
                    aug = blend_result.roll(shifts=1, dims=-2)
                elif augtype == "rmulroll":
                    aug = blend_result.roll(shifts=1, dims=-2).mul_(blend_result)
                elif augtype == "rmulrollc":
                    aug = blend_result.roll(shifts=1, dims=-1).mul_(blend_result)
                else:
                    errstr = f"Unknown augmentation type: {augtype}"
                    raise ValueError(errstr)
                aug_list.append(aug)
            if len(aug_list) > 1:
                blend_result = torch.cat(aug_list, dim=-1)
            del aug, aug_list, flat_a, flat_b
        norm_in = partial(
            cls.normalizing_in,
            centering_strength=centering_strength,
            centering_restore_strength=centering_restore_strength,
            variance_normalizing=variance_normalizing,
            aug_scale=feature_augmentation_scale,
            dim=flatten_start_dim,
            orig_features=orig_features,
        )
        if blend_strategy == "slice":
            flat_base = blend_result.clone()
            flat_base[..., :orig_features] = base.movedim(feature_dim, -1).flatten(
                start_dim=flatten_start_dim,
                end_dim=flatten_end_dim,
            )
            flat_base, base_mean, base_std = norm_in(flat_base)
        else:
            flat_base = base_mean = base_std = None
        blend_result, mean, std = norm_in(blend_result)
        dr = cls.decomp(blend_result, mode=decomp_mode, **(decomp_kwargs or {}))
        if blend_strategy == "slice" and flat_base is not None:
            db = cls.decomp(flat_base, mode=decomp_mode, **(decomp_kwargs or {}))
            dr = tuple(
                bc if c in blended_components else db[cidx]
                for cidx, (c, bc) in enumerate(zip("usv", dr, strict=True))
            )
            if (align_mode := align_mode.strip().lower()) in {"joint", "u", "v", "vh"}:
                temp = cls.align(
                    db if align_base else dr,
                    dr if align_base else db,
                    align_mode=align_mode,
                    invert=align_invert,
                )
                db, dr = (temp, dr) if align_base else (db, temp)
                del temp
        else:
            db = None

        u, s, vh = dr
        if rank_power_base != 1.0:
            s = s.abs().pow_(rank_power_base).copysign_(s)
        if db is not None and rank_power_blended != 1.0:
            db = (db[0], db[1].abs().pow_(rank_power_blended).copysign_(db[1]), db[2])
        size, offset = cls.get_size_with_offset(
            rank=s.shape[-1],
            size=ranks,
            offset=rank_offset,
        )
        if rank_start_scale != rank_end_scale:
            if rank_offset < 0:
                rank_start_scale, rank_end_scale = rank_end_scale, rank_start_scale
            rank_scales = torch.linspace(
                rank_start_scale,
                rank_end_scale,
                steps=size,
                dtype=a.dtype,
                device=a.device,
            ).unsqueeze(0)
            if rank_ramp_power != 0:
                rank_scales = torch.where(
                    rank_scales == 0,
                    0,
                    rank_scales.abs().pow_(rank_ramp_power).copysign_(rank_scales),
                )
        else:
            rank_scales = rank_start_scale
        rs = slice(offset, offset + size)
        # tqdm.write(
        #     f"RANK BLEND: slice={rs}, scales={rank_scales}, shape={blend_result.shape}, adj={adj_shape}",
        # )
        u, s, vh = u[..., rs], s[..., rs], vh[..., rs, :]
        if not isinstance(rank_scales, float) or rank_scales != 1.0:
            if use_log_rank_scales:
                s = s.abs().log1p_().copysign_(s)
            s *= rank_scales
            if use_log_rank_scales:
                s = s.abs().expm1_().copysign_(s)
        result = (u @ s.diag_embed() @ vh)[..., :orig_features]
        if result_scale != 1.0 and result_blend_mode is None:
            if std is None:
                result *= result_scale
            else:
                std *= result_scale
        result = cls.normalizing_out(
            result,
            mean=mean,
            std=std,
            centering_restore_strength=centering_restore_strength,
        )
        if blend_strategy == "slice" and db is not None:
            bu, bs, bvh = db
            size_before = rs.start
            size_after = bs.shape[-1] - rs.stop
            base_result = (
                (
                    bu[..., :size_before]
                    @ bs[..., :size_before].diag_embed()
                    @ bvh[..., :size_before, :]
                )
                if size_before > 0
                else None
            )
            if size_after > 0:
                temp = (
                    bu[..., rs.stop :]
                    @ bs[..., rs.stop :].diag_embed()
                    @ bvh[..., rs.stop :, :]
                )
                base_result = (
                    base_result.add_(temp) if base_result is not None else temp
                )
            if base_result is not None:
                base_result = cls.normalizing_out(
                    base_result[..., :orig_features],
                    mean=base_mean,
                    std=base_std,
                    centering_restore_strength=centering_restore_strength,
                )
                result += base_result

        result = result.reshape(adj_shape).movedim(-1, feature_dim).contiguous()
        if blend_strategy == "slice":
            return result
        if result_blend_mode is not None:
            return result_blend_mode(base, result, result_scale, **kwargs)
        if blend_strategy == "diff":
            return result.add_(base)
        raise RuntimeError("Unhandled blend_strategy")


class DistroAlignedBlend:
    @staticmethod
    def get_align_function(  # noqa: PLR0911
        amode: str | None,
        *,
        a: torch.Tensor,
        b: torch.Tensor,
        reference: torch.Tensor | None,
        start_dim: int,
        end_dim: int,
        scale_match_mad: float,
        quantile_abs_mode: bool,
        quantile_centered: bool,
        quantile_n_quantiles: int,
        quantile_restore_mean: bool,
    ) -> Callable[[torch.Tensor], torch.Tensor] | None:
        if amode is None:
            return None
        atyp, atc = amode[:2]
        atarget = reference if atc == "r" else (a if atc == "a" else b)
        if atyp == "d":
            if atc == "g":
                return partial(
                    force_gaussian_distribution,
                    start_dim=start_dim,
                    end_dim=end_dim,
                )
            return partial(
                match_distribution,
                reference=atarget,
                start_dim=start_dim,
                end_dim=end_dim,
            )
        if atyp == "s":
            if atc == "g":
                return partial(
                    robust_scale_match,
                    start_dim=start_dim,
                    end_dim=end_dim,
                    mad=scale_match_mad,
                )
            return partial(
                robust_scale_match,
                reference=atarget,
                start_dim=start_dim,
                end_dim=end_dim,
            )
        if atyp == "q":
            if atc == "g":
                atarget = None
                distro_name = (
                    amode[3:] if len(amode) > 3 and amode[2] == "_" else "gaussian"
                )
            else:
                distro_name = "gaussian"
            return partial(
                MatchDistroQuantiles.match_quantiles,
                reference=atarget,
                n_quantiles=quantile_n_quantiles,
                abs_mode=quantile_abs_mode,
                centered=quantile_centered,
                restore_mean=quantile_restore_mean,
                distribution_name=distro_name,
                start_dim=start_dim,
                end_dim=end_dim,
            )
        if atyp == "p":
            if atc != "g":
                raise ValueError(
                    "Projection alignment type only supports g as the second character",
                )
            return partial(
                MatchDistroQuantiles.project_to_quantiles,
                distribution_name=amode[3:]
                if len(amode) > 3 and amode[2] == "_"
                else "gaussian",
                start_dim=start_dim,
                end_dim=end_dim,
                centered=quantile_centered,
            )
        errstr = f"Unhandled alignment type: {amode}"
        raise RuntimeError(errstr)

    @classmethod
    def __call__(
        cls,
        a: torch.Tensor,
        b: torch.Tensor,
        *args: Any,
        blend_mode: str | Callable = torch.lerp,
        reference_blend_mode: str | Callable = torch.lerp,
        align_blend_mode: str | Callable = torch.lerp,
        # Blend strength for aligned output. No effect when not aligning
        # the result.
        align_a_blend: float | torch.Tensor = 1.0,
        align_b_blend: float | torch.Tensor = 1.0,
        align_result_blend: float | torch.Tensor = 1.0,
        # When using a reference and unset, will use the original ratio.
        reference_blend: float | torch.Tensor | None = None,
        reference: torch.Tensor | None = None,
        # Alignment specifiers use the following format:
        #   First character denotes match type, one of:
        #     d - distro, s - robust scale matching, q - quantile,
        #     p - quantile projection. Note: Only supports distribution references (g mode).
        #   Second character denotes the reference, one of:
        #     a - uses a as reference, b, r - uses the provided reference or blend,
        #     g - uses a distribution as the reference, by default Gaussian.
        #         Can also specify a distribution name like qg_cauchy.
        align_a: str | None = None,
        align_b: str | None = None,
        align_result: str | None = None,
        start_dim: int = 1,
        end_dim: int = -1,
        scale_match_mad: float = 0.6745,
        quantile_n_quantiles: int = 256,
        quantile_abs_mode: bool = False,
        # Used by q and p match modes.
        quantile_centered: bool = True,
        quantile_restore_mean: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        if len(args) == 0:
            raise ValueError("Missing ratio positional parameter")
        kwargs = pass_kwargs(kwargs)
        blend_function = get_blend_function(blend_mode)
        align_blend_function = get_blend_function(align_blend_mode)
        if align_a is None and align_b is None and align_result is None:
            return blend_function(a, b, *args, **kwargs)
        align_list = (align_a, align_b, align_result)
        need_ref = reference is None and any(
            val[1] == "r" for val in align_list if val is not None and len(val) > 1
        )
        if need_ref:
            ref_blend_function = get_blend_function(reference_blend_mode)
            ref_args = (
                reference_blend if reference_blend is not None else args[0],
                *args[1:],
            )
            reference = ref_blend_function(a, b, *ref_args, **kwargs)

        if not all(
            len(val) >= 2 and val[0] in "dsqp" and val[1] in "abrg"
            for val in align_list
            if val is not None
        ):
            raise ValueError("Invalid align target")
        get_af = partial(
            cls.get_align_function,
            a=a,
            b=b,
            reference=reference,
            start_dim=start_dim,
            end_dim=end_dim,
            scale_match_mad=scale_match_mad,
            quantile_abs_mode=quantile_abs_mode,
            quantile_centered=quantile_centered,
            quantile_restore_mean=quantile_restore_mean,
            quantile_n_quantiles=quantile_n_quantiles,
        )
        afa, afb, afout = (get_af(amode) for amode in align_list)
        if afa is not None:
            a = align_blend_function(a, afa(a), align_a_blend)
        if afb is not None:
            b = align_blend_function(b, afb(b), align_b_blend)
        result = blend_function(a, b, *args, **kwargs)
        if afout is None:
            return result
        return align_blend_function(result, afout(result), align_result_blend)


distro_aligned_blend = DistroAlignedBlend()


# Based on concept from Tangential Damping CFG: https://arxiv.org/abs/2503.18137
def tangential_damping_blend(
    a: torch.Tensor,
    b: torch.Tensor,
    t: float | torch.Tensor,
    *,
    damp_a: bool = True,
    start_dim: int = 1,
    blend_mode: str | Callable = torch.lerp,
    damp_blend_mode: str | Callable = torch.lerp,
    damp_blend: float = 1.0,
    references: tuple[str | torch.Tensor, ...] = ("a", "b"),
    rank_scales: tuple[int | float, ...] = (1.0, 0.0),
    # Will be trimmed to the same length as references or end-padded
    # with the last item if necessary.
    reference_scales: tuple[int | float, ...] = (1.0,),
    center_reference_strength: float = 0.0,
    center_result_strength: float = 0.0,
    mean_restore_strength: float | None = None,
    # Strength <= 0 disables norming.
    norm_strength: float = 0.0,
    norm_ord: float = 2,
    norm_power_mode: bool = False,
    # One of: svd, qr
    decomp_mode: str = "svd",
    eps: float | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    decomp_mode = decomp_mode.strip().lower()
    if decomp_mode not in {"svd", "qr"}:
        raise ValueError("Bad decomp_mode")
    rank_scales = tuple(rank_scales)
    references = tuple(references)
    if mean_restore_strength is None:
        mean_restore_strength = center_reference_strength
    if not all(
        isinstance(ri, torch.Tensor) or (isinstance(ri, str) and ri and ri in "AabB")
        for ri in references
    ):
        raise ValueError("Bad format for references")
    n_refs = len(references)
    if not reference_scales:
        reference_scales = (1.0,)
        uniform_ref_scales = True
    else:
        reference_scales = reference_scales[:n_refs]
        if not all(isinstance(rs, (float, int)) for rs in reference_scales):
            raise ValueError("Bad format for reference_scales")
        uniform_ref_scales = all(rs == reference_scales[0] for rs in reference_scales)
        if uniform_ref_scales:
            reference_scales = (reference_scales[0],)
        elif len(reference_scales) < n_refs:
            reference_scales = (
                *reference_scales,
                *(reference_scales[-1],) * (n_refs - len(reference_scales)),
            )
    if not (
        len(rank_scales) == n_refs
        and all(isinstance(i, (float, int)) for i in rank_scales)
    ):
        raise ValueError("Bad format for rank_scales")
    kwargs = pass_kwargs(kwargs)
    blend_function = get_blend_function(blend_mode)
    damp_blend_function = get_blend_function(damp_blend_mode)
    vanilla_lerp = damp_blend_mode in {torch.lerp, "lerp"}

    if damp_blend == 0.0 and vanilla_lerp:
        return blend_function(a, b, t, **kwargs)

    target, *references = torch.broadcast_tensors(
        a if damp_a else b,
        *(
            ri if isinstance(ri, torch.Tensor) else (a if ri in "Aa" else b)
            for ri in references
        ),
    )
    target_shape = target.shape
    target_flat, *references = (
        ti.flatten(start_dim=start_dim) for ti in (target, *references)
    )

    ref_matrix = torch.stack(references, dim=-2)
    if center_reference_strength != 0 or mean_restore_strength != 0:
        ref_mean = ref_matrix.mean(dim=-2, keepdim=True)
        if center_reference_strength != 0:
            ref_matrix -= (
                ref_mean
                if center_reference_strength == 1
                else ref_mean * center_reference_strength
            )
    else:
        ref_mean = None
    if norm_strength > 0:
        eps = get_eps(ref=ref_matrix, eps=eps)
        ref_norms = torch.linalg.vector_norm(
            ref_matrix,
            dim=-1,
            ord=norm_ord,
            keepdim=True,
        )
        if norm_power_mode and norm_strength != 1:
            ref_norms **= norm_strength
        ref_norms = ref_norms.clamp_min_(eps)
        ref_matrix = (
            ref_matrix.div_(ref_norms)
            if norm_power_mode or norm_strength == 1
            else ref_matrix.lerp_(ref_matrix / ref_norms, norm_strength)
        )
        del ref_norms
    if uniform_ref_scales:
        if reference_scales[0] != 1:
            ref_matrix *= reference_scales[0]
    else:
        ref_matrix *= ref_matrix.new_tensor(reference_scales).view(
            *(1,) * (ref_matrix.ndim - 2),
            -1,
            1,
        )
    if decomp_mode == "svd":
        basis = torch.linalg.svd(ref_matrix, full_matrices=False).Vh
    else:
        basis = torch.linalg.qr(ref_matrix.mT)[0].mT
    coords = target_flat.unsqueeze(-2) @ basis.mT
    coords *= target.new_tensor(rank_scales).view(*(1,) * (coords.ndim - 1), -1)
    damped = coords @ basis

    if center_result_strength != 0:
        damped_mean = damped.mean(dim=-1, keepdim=True)
        damped -= (
            damped_mean
            if center_result_strength == 1
            else damped_mean.mul_(center_result_strength)
        )
        del damped_mean

    if mean_restore_strength != 0 and ref_mean is not None:
        damped += (
            ref_mean
            if mean_restore_strength == 1
            else ref_mean.mul_(mean_restore_strength)
        )

    damped = damped.reshape(target_shape)
    del ref_matrix, ref_mean, coords, basis, target_flat

    if not (damp_blend == 1.0 and vanilla_lerp):
        damped = damp_blend_function(target, damped, damp_blend, **kwargs)
    a, b = (damped, b) if damp_a else (a, damped)
    return blend_function(a, b, t, **kwargs)


class VPBlend:
    @staticmethod
    def theoretical_std_linear_combination(
        *,
        coeff_b: torch.Tensor,
        std_a: torch.Tensor | None = None,
        std_b: torch.Tensor | None = None,
        coeff_a: torch.Tensor | None = None,
        rho: torch.Tensor | None = None,
        eps: float | None = None,
    ) -> torch.Tensor:
        eps = get_eps(ref=coeff_b, eps=eps)
        if coeff_a is None:
            coeff_a = 1.0 - coeff_b
        w_a = coeff_a if std_a is None else coeff_a * std_a
        w_b = coeff_b if std_b is None else coeff_b * std_b
        var = (w_a**2).add_(w_b**2)
        if rho is not None:
            var += (rho * 2.0).mul_(w_a).mul_(w_b)
        return var.relu_().sqrt_().clamp_min_(eps)

    @classmethod
    def theoretical_std_lerp(
        cls,
        *,
        alpha: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        return cls.theoretical_std_linear_combination(coeff_b=alpha, **kwargs)

    @classmethod
    def theoretical_std_inject(
        cls,
        *,
        alpha: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        return cls.theoretical_std_linear_combination(
            coeff_a=1.0,
            coeff_b=alpha,
            **kwargs,
        )

    @classmethod
    def theoretical_std_linear(
        cls,
        *,
        alpha: torch.Tensor,
        std_a: torch.Tensor,
        std_b: torch.Tensor,
        **_kwargs: Any,
    ) -> torch.Tensor:
        return ((1.0 - alpha) * std_a).add_(alpha * std_b)

    @classmethod
    def theoretical_std_slerp(
        cls,
        *,
        alpha: torch.Tensor,
        std_a: torch.Tensor,
        std_b: torch.Tensor,
        rho: torch.Tensor,
        dot_threshold: float = 0.9995,
        angle_limit_a: float | None = None,
        angle_limit_b: float | None = None,
        scale_angle: bool = False,
        shortest_path: bool = False,
        eps: float | None = None,
    ) -> torch.Tensor:
        eps = get_eps(ref=alpha, eps=eps)
        rho = rho.clamp(-1.0 + eps, 1.0 - eps)
        mask = rho.abs() > dot_threshold
        if shortest_path:
            rho_sign = rho.sign()
            rho_sign.masked_fill_(rho_sign == 0, 1.0)
            theta = rho.abs().acos_()
        else:
            rho_sign = None
            theta = rho.acos()

        lim_a_rad = None if angle_limit_a is None else -math.radians(angle_limit_a)
        lim_b_rad = None if angle_limit_b is None else math.radians(angle_limit_b)

        if scale_angle and lim_b_rad is not None:
            theta_t = theta.clamp_max(lim_b_rad) * alpha
        else:
            theta_t = theta * alpha

        if lim_b_rad is not None or lim_a_rad is not None:
            theta_t = theta_t.clamp_(min=lim_a_rad, max=lim_b_rad)

        sin_theta = theta.sin()
        sin_theta_t = theta_t.sin().masked_fill_(mask, 1.0)

        coeff_a = torch.where(
            mask,
            1.0 - alpha,
            theta.sub_(theta_t).sin_().div_(sin_theta),
        )
        coeff_b = torch.where(
            mask,
            alpha,
            sin_theta_t.div_(sin_theta),
        )
        if rho_sign is not None:
            coeff_b *= rho_sign

        return cls.theoretical_std_linear_combination(
            coeff_a=coeff_a,
            coeff_b=coeff_b,
            std_a=std_a,
            std_b=std_b,
            rho=rho,
            eps=eps,
        )

    @classmethod
    def theoretical_std_slerp_sp(cls, **kwargs: Any) -> torch.Tensor:
        return cls.theoretical_std_slerp(shortest_path=True, **kwargs)

    @classmethod
    def theoretical_std_trajectory(
        cls,
        *,
        alpha: torch.Tensor,
        std_a: torch.Tensor | None = None,
        std_b: torch.Tensor | None = None,
        slope: float = 1.0,
        # Inside [0, 1], choose how unequal stds transition: "linear" or "vp" (variance-preserving)
        transition: str = "linear",
        rho: torch.Tensor | None = None,
        eps: float | None = None,
    ) -> torch.Tensor:
        eps = get_eps(ref=alpha, eps=eps)
        if std_a is None:
            std_a = alpha.new_tensor(1.0)
        if std_b is None:
            std_b = alpha.new_tensor(1.0)

        alpha_clamped = alpha.clamp(0.0, 1.0)

        # 1. Base standard deviation curve on [0, 1]
        # (For unit inputs std_a = std_b = 1.0, both modes yield 1.0 identically)
        if transition == "vp":
            # Variance-preserving curved path
            base_std = cls.theoretical_std_linear_combination(
                coeff_a=(1.0 - alpha_clamped).sqrt_(),
                coeff_b=alpha_clamped.sqrt(),
                std_a=std_a,
                std_b=std_b,
                rho=rho,
                eps=eps,
            )
        else:
            # Linear transition between std_a and std_b
            base_std = ((1.0 - alpha_clamped) * std_a).add_(alpha_clamped * std_b)

        # 2. Extrapolation distances outside [0, 1]
        excess_high = (alpha - 1.0).clamp_min_(0.0)
        excess_low = (-alpha).clamp_min_(0.0)

        # 3. Piecewise linear scaling:
        # - High side (alpha > 1) scales outward from std_b
        # - Low side (alpha < 0) scales outward from std_a
        # - Middle (0 <= alpha <= 1) stays at base_std
        desired_std = torch.where(
            alpha > 1.0,
            std_b * (1.0 + slope * excess_high),
            torch.where(
                alpha < 0.0,
                std_a * (1.0 + slope * excess_low),
                base_std,
            ),
        )

        return desired_std.clamp_min_(eps)

    @classmethod
    def theoretical_std_trajectory_vp(cls, **kwargs: Any) -> torch.Tensor:
        return cls.theoretical_std_trajectory(transition="vp", **kwargs)

    THEORETICAL_STD_HANDLERS = {  # noqa: RUF012
        "lerp": theoretical_std_lerp,
        "slerp": theoretical_std_slerp,
        "inject": theoretical_std_inject,
        "slerp_sp": theoretical_std_slerp_sp,
        "linear": theoretical_std_linear,
        "trajectory_linear": theoretical_std_trajectory,
        "trajectory_vp": theoretical_std_trajectory,
    }

    class _VPBlendInputs(NamedTuple):
        a: torch.Tensor
        b: torch.Tensor
        alpha: torch.Tensor
        std_a: torch.Tensor
        std_b: torch.Tensor
        rho: torch.Tensor
        output_std_a: torch.Tensor
        output_std_b: torch.Tensor
        output_rho: torch.Tensor
        output_alpha: torch.Tensor
        a_m: torch.Tensor | None
        b_m: torch.Tensor | None
        a_c: torch.Tensor | None
        b_c: torch.Tensor | None
        center_strength: float
        mean_restore_strength: float
        dim: int | tuple[int, ...]

        @classmethod
        def build(
            cls,
            *,
            a: torch.Tensor,
            b: torch.Tensor,
            alpha: float | torch.Tensor,
            std_a: float | torch.Tensor | None,
            std_b: float | torch.Tensor | None,
            set_std_a: bool = False,
            set_std_b: bool = False,
            rho: float | torch.Tensor | None,
            rho_multiplier: float,
            use_pearson_correlation: bool,
            output_std_a: float | torch.Tensor | None,
            output_std_b: float | torch.Tensor | None,
            output_rho: float | torch.Tensor | None,
            output_alpha: float | torch.Tensor | None,
            center_strength: float,
            mean_restore_strength: float,
            post_scaling: bool = True,
            dim: int | tuple[int, ...],
            eps: float,
        ) -> Self:
            a_m = b_m = a_c = b_c = None
            need_centered = rho is None and use_pearson_correlation
            set_std_a = set_std_a and std_a is not None
            set_std_b = set_std_b and std_b is not None
            orig_std_a, orig_std_b = std_a, std_b
            need_std_a = need_centered or std_a is None or set_std_a
            need_std_b = need_centered or std_b is None or set_std_b
            if need_std_a:
                std_a, a_m = torch.std_mean(a, dim=dim, keepdim=True)
                std_a = std_a.clamp_min_(eps)
                if set_std_a:
                    a = a * (orig_std_a / std_a)
                    std_a.fill_(1.0)
                if need_centered:
                    a_c = a - a_m
            if need_std_b:
                std_b, b_m = torch.std_mean(b, dim=dim, keepdim=True)
                std_b = std_b.clamp_min_(eps)
                if set_std_b:
                    b = b * (orig_std_b / std_b)
                    std_b.fill_(1.0)
                if need_centered:
                    b_c = b - b_m
            if rho is None:
                if need_centered:
                    # Pearson correlation mode
                    cov = (a_c * b_c).mean(dim=dim, keepdim=True)
                    rho = cov.div_((std_a * std_b).clamp_min_(eps))
                else:
                    norm_a, norm_b = (
                        (tv**2).mean(dim=dim, keepdim=True).sqrt_() for tv in (a, b)
                    )
                    rho = (
                        (a * b)
                        .mean(dim=dim, keepdim=True)
                        .div_(norm_a.mul_(norm_b).clamp_min_(eps))
                    )
                    del norm_a, norm_b
                if rho_multiplier != 1:
                    rho *= rho_multiplier
                rho = rho.clamp_(-1.0, 1.0)
            else:
                if not isinstance(rho, torch.Tensor):
                    rho = a.new_tensor(rho)
                rho = (rho * rho_multiplier).clamp_(-1.0, 1.0)
            if not (post_scaling or center_strength == 0):
                if a_m is None or b_m is None:
                    a_m, b_m = (tv.mean(dim=dim, keepdim=True) for tv in (a, b))
                if center_strength != 1:
                    a_c = a - a_m * center_strength
                    b_c = b - b_m * center_strength
                elif not need_centered:
                    a_c = a - a_m
                    b_c = b - b_m
            if not isinstance(alpha, torch.Tensor):
                alpha = a.new_tensor(alpha)
            if alpha.ndim < a.ndim:
                alpha = alpha.reshape(*alpha.shape, *(1,) * (a.ndim - alpha.ndim))
            if output_alpha is None:
                output_alpha = alpha
            else:
                if not isinstance(output_alpha, torch.Tensor):
                    output_alpha = a.new_tensor(output_alpha)
                if output_alpha.ndim < a.ndim:
                    output_alpha = output_alpha.reshape(
                        *output_alpha.shape,
                        *(1,) * (a.ndim - output_alpha.ndim),
                    )
            t_set = tuple(
                tval.to(a) if isinstance(tval, torch.Tensor) else a.new_tensor(tval)
                for tval in (alpha, std_a, std_b, rho)
            )
            t_set = (
                *t_set,
                *(
                    itv if otv is None else torch.as_tensor(otv).to(itv)
                    for itv, otv in zip(
                        t_set[1:],
                        (output_std_a, output_std_b, output_rho),
                        strict=True,
                    )
                ),
            )
            alpha, std_a, std_b, rho, output_std_a, output_std_b, output_rho = (
                torch.broadcast_tensors(*t_set)
            )
            return cls(
                a=a,
                b=b,
                alpha=alpha,
                std_a=std_a,
                std_b=std_b,
                rho=rho,
                output_alpha=output_alpha,
                output_std_a=output_std_a,
                output_std_b=output_std_b,
                output_rho=output_rho,
                a_m=a_m,
                b_m=b_m,
                a_c=a_c,
                b_c=b_c,
                center_strength=center_strength,
                mean_restore_strength=mean_restore_strength,
                dim=dim,
            )

        def pre_scaling(self, *, scale: torch.Tensor) -> Self:
            out = self._replace(a_m=None, b_m=None, a_c=None, b_c=None)
            if self.center_strength == 0 or self.a_c is None or self.b_c is None:
                a, b = self.a * scale, self.b * scale
                return out._replace(a=a, b=b)
            a, b = self.a_c.mul_(scale), self.b_c.mul_(scale)
            if self.mean_restore_strength == 0 or self.a_m is None or self.b_m is None:
                return out._replace(a=a, b=b)
            a_m, b_m = self.a_m, self.b_m
            if self.mean_restore_strength != 1:
                a_m *= self.mean_restore_strength
                b_m *= self.mean_restore_strength
            a += a_m
            b += b_m
            return out._replace(a=a, b=b)

        def post_scaling(
            self,
            *,
            result: torch.Tensor,
            scale: torch.Tensor,
        ) -> torch.Tensor:
            if self.center_strength == 0:
                return result.mul_(scale)
            r_m = result.mean(dim=self.dim, keepdim=True)
            result -= r_m * self.center_strength if self.center_strength != 1 else r_m
            result *= scale
            if self.mean_restore_strength == 0:
                return result
            if self.mean_restore_strength != 1:
                r_m *= self.mean_restore_strength
            result += r_m
            return result

    @classmethod
    def blend(
        cls,
        a: torch.Tensor,
        b: torch.Tensor,
        t: float | torch.Tensor,
        *,
        blend_mode: str | Callable = torch.lerp,
        # If you set the following 3 parameters, the value will be
        # dynamically determined. This may be compute intensive.
        std_a: float | torch.Tensor | None = 1.0,
        std_b: float | torch.Tensor | None = 1.0,
        # Adjusts the input to the specified std. Ignored if the item is unset.
        set_std_a: bool = False,
        set_std_b: bool = False,
        # Correlation coefficient.
        rho: float | torch.Tensor | None = 0.0,
        rho_multiplier: float = 1.0,
        # Only used if rho is set to None.
        use_pearson_correlation: bool = False,
        output_alpha_multiplier: float = 1.0,
        # The following output parameters will fall back to whatever the non-output
        # version is set to if unset.
        output_std_a: float | torch.Tensor | None = None,
        output_std_b: float | torch.Tensor | None = None,
        output_rho: float | torch.Tensor | None = None,
        # Must have a shape compatible with t if it's a tensor.
        output_alpha: float | torch.Tensor | None = None,
        center_strength: float = 0.0,
        # Restores at the same strength as centering if unset. Only applies when centering.
        mean_restore_strength: float | None = None,
        # Controls whether variance is adjusted by manipulating the output of
        # the blend functions or its inputs (less efficient/reliable).
        post_scaling: bool = True,
        output_scale_multiplier: float = 1.0,
        target_std: float | torch.Tensor | None = None,
        # Incompatible with disabling post_scaling. When enabled, forces the output
        # std to be exactly the target.
        measure_output: bool = False,
        # Behavior modes support:
        #   lerp, slerp, inject, slerp_sp, linear, trajectory_vp, trajectory_linear
        # Blend mode expected effect on variance, not used if measure_output is enabled.
        mode_behavior: str = "lerp",
        # Behavior for output variance. Not used if target_std is set.
        result_behavior: str = "slerp",
        dim: int | tuple[int, ...] | None = None,
        eps: float | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if measure_output and not post_scaling:
            raise ValueError(
                "measure_output is incompatible with disabling post scaling.",
            )
        mode_std_fun = cls.THEORETICAL_STD_HANDLERS.get(mode_behavior)
        if mode_std_fun is None:
            raise ValueError("Bad mode_behavior parameter")
        mode_std_fun = partial(mode_std_fun.__func__, cls)
        if target_std is None:
            result_std_fun = cls.THEORETICAL_STD_HANDLERS.get(result_behavior)
            if result_std_fun is None:
                raise ValueError("Bad result_behavior parameter")
            result_std_fun = partial(result_std_fun.__func__, cls)
        else:
            result_std_fun = None
        blend_function = get_blend_function(blend_mode)
        kwargs = pass_kwargs(kwargs)
        if target_std is None and mode_behavior == result_behavior:
            return blend_function(a, b, t, **kwargs)
        eps = get_eps(ref=a, eps=eps)
        if dim is None:
            dim = tuple(range(1, a.ndim)) if a.ndim > 1 else -1
        if rho_multiplier == 0.0:
            rho = 0.0
        mean_restore_strength = (
            0.0
            if center_strength == 0
            else (
                center_strength
                if mean_restore_strength is None
                else mean_restore_strength
            )
        )
        if output_alpha_multiplier != 1:
            output_alpha = (
                output_alpha if output_alpha is not None else t
            ) * output_alpha_multiplier
        p = cls._VPBlendInputs.build(
            a=a,
            b=b,
            alpha=t,
            std_a=std_a,
            std_b=std_b,
            set_std_a=set_std_a,
            set_std_b=set_std_b,
            rho=rho,
            rho_multiplier=rho_multiplier,
            use_pearson_correlation=use_pearson_correlation,
            output_alpha=output_alpha,
            output_std_a=output_std_a,
            output_std_b=output_std_b,
            output_rho=output_rho,
            center_strength=center_strength,
            mean_restore_strength=mean_restore_strength,
            post_scaling=post_scaling,
            dim=dim,
            eps=eps,
        )
        del a, b
        if target_std is not None:
            desired_std = target_std
        else:
            desired_std = result_std_fun(
                alpha=p.alpha,
                std_a=p.output_std_a,
                std_b=p.output_std_b,
                rho=p.output_rho,
            )
        if not measure_output:
            theoretical_std = mode_std_fun(
                alpha=p.alpha,
                std_a=p.std_a,
                std_b=p.std_b,
                rho=p.rho,
            )
            scale = desired_std / theoretical_std.clamp_min_(eps)
            if output_scale_multiplier not in {1, 0}:
                scale *= output_scale_multiplier
            if not post_scaling:
                p = p.pre_scaling(scale=scale)
        result = blend_function(p.a, p.b, t, **kwargs)
        if measure_output:
            scale = desired_std / result.std(dim=dim, keepdim=True).clamp_min_(eps)
            if output_scale_multiplier not in {1, 0}:
                scale *= output_scale_multiplier
        return p.post_scaling(result=result, scale=scale) if post_scaling else result


vp_blend = VPBlend.blend


def topk_blend(  # noqa: PLR0911
    a: torch.Tensor,
    b: torch.Tensor,
    t: float | torch.Tensor,
    *,
    # mask, inv_mask
    mask_mode: str | None = None,
    # pct, inv_pct
    topk_scale_mode: str | None = None,
    topk_scale_ramp_offset: float = 0.0,
    topk_scale_ramp_start: float | None = None,
    topk_scale_ramp_end: float | None = None,
    topk_scale_ramp_power: float = 1.0,
    topk_scale_base: float | None = None,
    topk_abs: bool = False,
    # a, b, diff
    topk_target: str | torch.Tensor = "a",
    topk_largest: bool = True,
    # value, a, b
    mask_base_mode: str = "value",
    mask_value: float = -math.inf,
    dim: int = -1,
    blend_mode: str | Callable = torch.lerp,
    k: int = 128,
    **kwargs: Any,
):
    if dim < 0:
        dim = a.ndim + dim
    topk_target, topk_scale_mode, mask_base_mode, mask_mode = (
        s.strip().lower() if isinstance(s, str) else s
        for s in (topk_target, topk_scale_mode, mask_base_mode, mask_mode)
    )  # ty: ignore[invalid-assignment]
    kwargs = pass_kwargs(kwargs)
    blend_function = get_blend_function(blend_mode)
    if k < 1:
        return blend_function(a, b, t, **kwargs)
    if not isinstance(t, torch.Tensor):
        t = a.new_tensor(t)
    if isinstance(topk_target, torch.Tensor):
        tk_target = topk_target.to(a)
    elif topk_target == "a":
        tk_target = a
    elif topk_target == "b":
        tk_target = b
    elif topk_target == "diff":
        tk_target = a - b
    print(f"\nTK BLEND: k={k}, tk_target={tk_target.shape}")
    if k >= tk_target.shape[dim]:
        return blend_function(a, b, t, **kwargs)
    if topk_abs:
        tk_target = tk_target.abs()
    k_i = torch.topk(tk_target, k=k, dim=dim, largest=topk_largest).indices
    del tk_target
    if topk_scale_mode in {"pct", "inv_pct"}:
        inv_pct = topk_scale_mode == "inv_pct"
        if topk_scale_ramp_start is None:
            topk_scale_ramp_start = 0.0 if inv_pct else 1.0
        if topk_scale_ramp_end is None:
            topk_scale_ramp_end = 1.0 if inv_pct else 0.0
        t_ramp = torch.linspace(
            topk_scale_ramp_start,
            topk_scale_ramp_end,
            k + 1,
            dtype=a.dtype,
            device=a.device,
        )
        t_ramp = t_ramp[1:] if inv_pct else t_ramp[:-1]
        if topk_scale_ramp_offset != 0:
            t_ramp += topk_scale_ramp_offset
        if topk_scale_ramp_power != 1:
            t_ramp = t_ramp.abs().pow_(topk_scale_ramp_power).copysign_(t_ramp)
        t_ramp = t_ramp.reshape(*(-1 if didx == dim else 1 for didx in range(a.ndim)))
        if topk_scale_base is None:
            topk_scale_base = 1.0 if inv_pct else 0.0
        t_mult = torch.full_like(a, topk_scale_base)
        t = t_mult.scatter_(dim, k_i, t_ramp.broadcast_to(k_i.shape)).mul_(t)
    blended = blend_function(a, b, t, **kwargs)
    if mask_mode is None:
        return blended
    if mask_mode not in {"mask", "inv_mask"}:
        raise ValueError("Bad mask_mode")
    if mask_base_mode not in {"value", "a", "b"}:
        raise ValueError("Bad mask_base_mode")
    if mask_base_mode == "value":
        if mask_mode == "mask":
            return torch.full_like(blended, mask_value).scatter_(dim, k_i, blended)
        if mask_mode == "inv_mask":
            return blended.scatter_(dim, k_i, blended.new_tensor(mask_value))
    base = a if mask_base_mode == "a" else b
    if mask_mode == "mask":
        return base.scatter(dim, k_i, blended)
    if mask_mode == "inv_mask":
        return blended.scatter_(dim, k_i, base)
    raise RuntimeError("Impossible")


def softmax_blend(
    a: torch.Tensor,
    b: torch.Tensor,
    t: torch.Tensor | float,
    *,
    blend_mode: str | Callable = torch.lerp,
    offset_blend_mode: str | Callable | None = None,
    offset_blend: float | None = None,
    offset_scale: float = 1.0,
    log_softmax_offset: torch.Tensor | None = None,
    log_mode: bool = True,
    dim: int | tuple[int, ...] | None = None,
    eps: float | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    if dim is None:
        dim = 0 if a.ndim < 2 else tuple(range(1, a.ndim))
    a_lsm_offset = torch.logsumexp(a, dim=dim, keepdim=True)
    b_lsm_offset = torch.logsumexp(b, dim=dim, keepdim=True)
    if offset_scale != 1:
        a_lsm_offset *= offset_scale
        b_lsm_offset *= offset_scale
    if not isinstance(t, torch.Tensor):
        t = a.new_tensor(t)
    a = a - a_lsm_offset
    b = b - b_lsm_offset
    if not log_mode:
        a, b = a.exp_(), b.exp_()
    blend_function = get_blend_function(blend_mode)
    if log_softmax_offset is None:
        offset_blend_function = (
            blend_function
            if offset_blend_mode is None
            else get_blend_function(offset_blend_mode)
        )
    else:
        log_softmax_offset = log_softmax_offset.to(a)
    kwargs = pass_kwargs(kwargs)
    blended = blend_function(a, b, t, **kwargs)
    if not log_mode:
        eps = get_eps(ref=blended, eps=eps)
        blended = blended.clamp_min_(eps).log_()
    if log_softmax_offset is not None:
        return blended.add_(
            log_softmax_offset * offset_scale
            if offset_scale != 1
            else log_softmax_offset,
        )
    offset_t = t if offset_blend is None else t.new_tensor(offset_blend)
    blended_offset = offset_blend_function(a_lsm_offset, b_lsm_offset, offset_t)
    return blended.add_(blended_offset)


def quantile_blend(
    a: torch.Tensor,
    b: torch.Tensor,
    t: float | torch.Tensor,
    *,
    blend_mode: str | Callable = torch.lerp,
    # blend_function: Callable = torch.lerp,
    quantiles: tuple[float, ...] = (0.5, 0.75, 0.9, 1.0),
    scales: tuple[float, ...] = (2.0, 1.0, 0.5, 0.25),
    # Reference tensor or one of:
    #   diffab, diffba, a, b, max, min, maxabs, minabs, avgabs, maxabdiffabs, minabdiffabs, avgabdiff
    quantile_reference: str | torch.Tensor = "diffab",
    abs_quantiles: bool = True,
    ease_mode: str | EaseFunction = "smoothstep",
    min_blend: float | None = None,
    max_blend: float | None = None,
    # When set implies using the step ease mode with the specified transition point.
    ease_step_threshold: float | None = None,
    # Inverts the quantile progress. Not recommended.
    ease_invert: bool = False,
    # Mutually exclusive with setting ease_step_threshold.
    ease_margin: float | None = None,
    # Only used when ease_margin is set. Controls whether the margin is at end of the
    # quantile bracket or middle.
    ease_end_margin: bool = True,
    # Only used when step threshold is unset and a poly smooth(er,est)step mode is specified.
    ease_poly_smoothstep_power: float | None = None,
    # Clamps the ease output to ensure it stays in the 0..1 range.
    ease_clamp: bool = True,
    dim: int = -1,
    eps: float | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    kwargs = pass_kwargs(kwargs)
    eps = get_eps(ref=a, eps=eps)
    blend_function = get_blend_function(blend_mode)
    if isinstance(ease_mode, str):
        ease_function = Easing.get_ease_function(
            mode=ease_mode,
            smoothstep_power=ease_poly_smoothstep_power,
            margin=ease_margin,
            end_margin=ease_end_margin,
            step_threshold=ease_step_threshold,
            invert=ease_invert,
            clamp=ease_clamp,
        )
    else:
        ease_function = ease_mode

    n_q = len(quantiles)
    scales = scales[:n_q]
    n_scales = len(scales)
    if n_q < 1 or not n_scales:
        return blend_function(a, b, t, **kwargs)
    if n_scales < n_q:
        scales = (*scales, *(scales[-1],) * (n_q - n_scales))
    if not (
        all(isinstance(q, float) and 0.0 <= q <= 1.0 for q in quantiles)
        and tuple(sorted(quantiles)) == quantiles
        and len(tuple(frozenset(quantiles))) == n_q
    ):
        raise ValueError(
            "Bad quantile value, must be an ascending sequence of unique float values between 0 and 1",
        )
    if not all(isinstance(scale, float) for scale in scales):
        raise ValueError("Bad scale value, must be a sequence of floats")

    ref = quantile_reference
    cloned_ref = False
    if isinstance(ref, str):
        ref = ref.strip().lower()
        orig_ref_mode = ref
        cloned_ref = ref not in ("a", "b")
        if ref == "diffab":
            ref = a - b
        elif ref == "diffba":
            ref = b - a
        elif ref == "a":
            ref = a
        elif ref == "b":
            ref = b
        elif ref == "minabs":
            ref = a.abs().minimum(b.abs())
        elif ref == "maxabs":
            ref = a.abs().maximum(b.abs())
        elif ref == "minabdiffabs":
            ref = a.abs().minimum(b.abs()).minimum((a - b).abs_())
        elif ref == "maxabdiffabs":
            ref = a.abs().maximum(b.abs()).maximum((a - b).abs_())
        elif ref == "avgabs":
            ref = a.abs().lerp_(b.abs(), 0.5)
        elif ref == "avgabdiffabs":
            ref = torch.stack(
                (
                    a.abs(),
                    b.abs(),
                    (a - b).abs_(),
                ),
                dim=-1,
            ).mean(dim=-1, keepdim=False)
        elif ref == "min":
            ref = a.minimum(b)
        elif ref == "max":
            ref = a.maximum(b)
        else:
            raise ValueError("unhandled quantile_reference mode")
    else:
        orig_ref_mode = ""
        ref = ref.to(a)
    if abs_quantiles and not orig_ref_mode.endswith("abs"):
        ref = ref.abs_() if cloned_ref else ref.abs()

    # Compute the value thresholds corresponding to the quantile knots
    q_tensor = ref.new_tensor(quantiles)

    # Get threshold values at these quantiles ([num_q, ...])
    val_thresholds = torch.quantile(ref, q_tensor, dim=dim, keepdim=True)

    # Start with the lowest bracket scale
    t_scale = torch.full_like(ref, scales[0])

    # Smoothly ramp between knots
    for i in range(len(quantiles) - 1):
        v_low, v_high = val_thresholds[i : i + 2]
        s_low, s_high = scales[i : i + 2]

        # Normalized progress between the two quantile knots: [0.0, 1.0]
        knot_progress = ref - v_low
        knot_progress /= (v_high - v_low).clamp_min_(eps)
        knot_progress = knot_progress.clamp_(0.0, 1.0)

        # Smooth cosine or linear ease between scale knots
        interp_scale = ease_function(knot_progress).mul_(s_high - s_low).add_(s_low)

        # Apply where ref falls into this bracket
        mask = ref >= v_low
        mask &= ref <= v_high
        t_scale = torch.where(mask, interp_scale, t_scale)

    # For values exceeding the highest quantile knot
    t_scale = t_scale.masked_fill_(ref > val_thresholds[-1], scales[-1])

    # 4. Modulate t and clamp
    effective_t = t_scale.mul_(t)
    if min_blend is not None and max_blend is not None:
        effective_t = effective_t.clamp_(min_blend, max_blend)
    else:
        if min_blend is not None:
            effective_t = effective_t.clamp_min_(min_blend)
        if max_blend is not None:
            effective_t = effective_t.clamp_max_(max_blend)

    return blend_function(a, b, effective_t, **kwargs)


def frac_blend(
    a: torch.Tensor,
    b: torch.Tensor,
    t: float | torch.Tensor,
    *,
    blend_mode: str | Callable = torch.lerp,
    combine_blend_mode: str | Callable = "inject",
    combine_scale: float = 1.0,
    # If unset, the value passes through. Otherwise true -> fraction, false -> integer portion.
    frac_a: bool | None = True,
    frac_b: bool | None = True,
    frac_blended: bool | None = None,
    # If unset, adding the base is skipped.
    base_a: bool | None = True,
    use_original_base: bool = True,
    frac_base: bool | None = False,
    # Scale the opposite side is subtracted at (i.e. int side if you want the fraction).
    frac_a_scale: float = 1.0,
    frac_b_scale: float = 1.0,
    frac_blended_scale: float = 1.0,
    frac_base_scale: float = 1.0,
    **kwargs: Any,
) -> torch.Tensor:
    a_orig, b_orig = a, b
    bf = get_blend_function(blend_mode)
    cbf = get_blend_function(combine_blend_mode)
    kwargs = pass_kwargs(kwargs)

    def maybe_frac(
        tensor: torch.Tensor,
        toggle: bool | None,
        scale: float = 1.0,
    ) -> torch.Tensor:
        if toggle is None or scale == 0:
            return tensor
        if scale == 1:
            return tensor.frac() if toggle else tensor.trunc()
        tosub = (tensor.trunc() if toggle else tensor.frac()).mul_(scale)
        return tensor - tosub

    a = maybe_frac(a, frac_a, frac_a_scale)
    b = maybe_frac(b, frac_b, frac_b_scale)
    blended = bf(a, b, t, **kwargs)
    blended = maybe_frac(blended, frac_blended, frac_blended_scale)
    if base_a is None:
        return blended
    base = (a_orig if base_a else b_orig) if use_original_base else (a if base_a else b)
    base = maybe_frac(base, frac_base, frac_base_scale)
    return cbf(base, blended, base.new_tensor(combine_scale), **kwargs)


def covariance_blend(
    a: torch.Tensor,
    b: torch.Tensor,
    t: torch.Tensor,
    *,
    blend_mode: str | Callable = torch.lerp,
    # One of b_to_blend, a_to_blend, blend_to_a, blend_to_b, a_to_b, b_to_a
    cov_mode: str = "b_to_blend",
    cov_blend_mode: str | Callable | None = None,
    cov_blend: float = 0.5,
    cov_scale: float = 1.0,
    cov_blend_relative: bool = False,
    log_cov_mode: bool = False,
    mean_blend_mode: str | Callable | None = None,
    mean_blend: float = 0.25,
    center_mean_scale: float = 1.0,
    mean_restore_scale: float = 1.0,
    mean_blend_relative: bool = False,
    flatten_start_dim: int = -2,
    eps: float | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    if cov_mode not in {
        "b_to_blend",
        "a_to_blend",
        "blend_to_a",
        "blend_to_b",
        "a_to_b",
        "b_to_a",
    }:
        raise ValueError("Bad cov mode")
    if cov_scale == 0:
        raise ValueError("cov_scale can't be exactly 0.")
    kwargs = pass_kwargs(kwargs)
    bf = get_blend_function(blend_mode)
    cbf = get_blend_function(cov_blend_mode) or bf
    mbf = get_blend_function(mean_blend_mode) or bf
    eps = get_eps(eps=eps, ref=a)
    tiny_eps = torch.finfo(a.dtype).tiny

    def clamp_tiny_(val: torch.Tensor) -> torch.Tensor:
        clamp_target = val.amax(dim=-1, keepdim=True).mul_(eps).clamp_min_(tiny_eps)
        return val.clamp_min_(clamp_target)

    shape = a.shape
    if cov_mode in {"a_to_blend", "b_to_blend", "blend_to_a", "blend_to_b"}:
        blended = bf(a, b, t, **kwargs)
        if cov_mode in {"a_to_blend", "b_to_blend"}:
            a, b = (a, blended) if cov_mode == "a_to_blend" else (b, blended)
        else:
            a, b = (blended, a) if cov_mode == "blend_to_a" else (blended, b)
    if cov_mode == "b_to_a":
        a, b = b, a
    a_flat = a.flatten(start_dim=flatten_start_dim)
    b_flat = b.flatten(start_dim=flatten_start_dim)
    n = a_flat.shape[-1]
    if center_mean_scale == 0.0:
        a_mean = b_mean = None
    else:
        a_mean = a_flat.mean(dim=-1, keepdim=True)
        b_mean = b_flat.mean(dim=-1, keepdim=True)
        if center_mean_scale != 1:
            a_mean *= center_mean_scale
            b_mean *= center_mean_scale
        a_flat = a_flat - a_mean
        b_flat = b_flat - b_mean
        if mean_restore_scale == 0:
            a_mean = b_mean = None
    a_cov, b_cov = ((tv @ tv.mT).div_(n) for tv in (a_flat, b_flat))
    cov_blend = t * cov_blend if cov_blend_relative else t.new_tensor(cov_blend)
    mean_blend = t * mean_blend if mean_blend_relative else t.new_tensor(mean_blend)
    evals_a, evecs_a = torch.linalg.eigh(a_cov)
    evals_a = clamp_tiny_(evals_a)
    # a_cov^{-1/2}
    inv_sqrt_a = (
        evecs_a * (evals_a.rsqrt() if log_cov_mode else evals_a.rsqrt_()).unsqueeze(-2)
    ) @ evecs_a.mT

    if not log_cov_mode:
        # Exact blended target covariance (guaranteed symmetric PSD for alpha in [0, 1])
        target_cov = cbf(a_cov, b_cov, cov_blend, **kwargs)
        target_cov = (target_cov + target_cov.mT).mul_(0.5)

        # target_cov^{1/2}
        evals_t, evecs_t = torch.linalg.eigh(target_cov)
        sqrt_t = (evecs_t * clamp_tiny_(evals_t).sqrt_().unsqueeze(-2)) @ evecs_t.mT
    else:
        log_a = (evecs_a * evals_a.log_().unsqueeze(-2)) @ evecs_a.mT

        evals_b, evecs_b = torch.linalg.eigh(b_cov)
        log_b = (evecs_b * clamp_tiny_(evals_b).log_().unsqueeze(-2)) @ evecs_b.mT

        log_t = cbf(log_a, log_b, cov_blend, **kwargs)
        log_t = (log_t + log_t.mT).mul_(0.5)
        evals_t, evecs_t = torch.linalg.eigh(log_t)
        evals_t = evals_t.mul_(0.5).exp_()
        sqrt_t = (evecs_t * evals_t.unsqueeze(-2)) @ evecs_t.mT

    # Transform: T = target_cov^{1/2} @ a_cov^{-1/2}
    out = (sqrt_t @ inv_sqrt_a) @ a_flat
    if cov_scale != 1:
        out *= math.copysign(math.sqrt(abs(cov_scale)), cov_scale)
    if a_mean is not None and b_mean is not None and mean_restore_scale:
        blended_mean = mbf(a_mean, b_mean, mean_blend, **kwargs)
        if mean_restore_scale != 1:
            blended_mean *= mean_restore_scale
        out += blended_mean
    out = out.reshape(shape)
    if cov_mode not in {"a_to_b", "b_to_a"}:
        return out
    a, b = (out, b) if cov_mode == "a_to_b" else (b, out)
    return bf(a, b, t, **kwargs)


BLEND_FUNCTIONS = {
    "wavelet_b_hi_100_lo_0": BlendMode(
        f=wavelet_blend,
        blend_yl_offset=0.0,
        blend_yh_offset=1.0,
        wave="db4",
        level=8,
    ),
    "wavelet_b_hi_0_lo_100": BlendMode(
        f=wavelet_blend,
        blend_yl_offset=1.0,
        blend_yh_offset=0.0,
        wave="db4",
        level=8,
    ),
    "tiered_blend": BlendMode(
        tiered_blend,
        visible=False,
    ),
    "geodesic_square_matrix": BlendMode(geodesic_square_matrix),
    "fft_blend": BlendMode(fft_blend),
    "fft_phase_blend": BlendMode(partial(fft_blend, magnitude_blend_multiplier=0.0)),
    "fft_magnitude_blend": BlendMode(partial(fft_blend, phase_blend_multiplier=0.0)),
    "decomp_rank_blend": BlendMode(DecompBlend.rank_slice_blend),
    "decomp_diff": BlendMode(DecompBlend.rank_blend),
    "distro_aligned": BlendMode(partial(distro_aligned_blend, align_b="da")),
    "distro_aligned_result": BlendMode(
        partial(distro_aligned_blend, align_result="da"),
    ),
    "gaussian_aligned_result": BlendMode(
        partial(distro_aligned_blend, align_result="dg"),
    ),
    "gaussian_aligned": BlendMode(
        partial(
            distro_aligned_blend,
            align_a="dg",
            align_b="dg",
            align_result="dg",
        ),
    ),
    "tangential_damping": BlendMode(tangential_damping_blend),
    "variance_preserving_lerp": BlendMode(
        vp_blend,
        blend_mode="lerp",
        mode_behavior="lerp",
        result_behavior="linear",
        use_pearson_correlation=True,
    ),
    "variance_squashing_slerp": BlendMode(
        vp_blend,
        blend_mode="slerp",
        mode_behavior="slerp",
        result_behavior="linear",
        use_pearson_correlation=False,
    ),
    "variance_preserving_lerp_measured": BlendMode(
        vp_blend,
        blend_mode="lerp",
        mode_behavior="lerp",
        result_behavior="linear",
        use_pearson_correlation=True,
        rho=None,
        std_a=None,
        std_b=None,
    ),
    "variance_squashing_slerp_measured": BlendMode(
        vp_blend,
        blend_mode="slerp",
        mode_behavior="slerp",
        result_behavior="lerp",
        use_pearson_correlation=False,
        rho=None,
        std_a=None,
        std_b=None,
    ),
    "topk_blend": BlendMode(topk_blend),
    "log_softmax_blend": BlendMode(softmax_blend),
    "softmax_blend": BlendMode(softmax_blend, log_mode=False),
    "quantile_blend": BlendMode(quantile_blend),
    "ease_blend": BlendMode(ease_blend),
    "frac_blend": BlendMode(frac_blend),
    "frac_blend_relaxed": BlendMode(
        frac_blend,
        frac_a_scale=0.999,
        frac_b_scale=0.999,
        frac_blended_scale=0.999,
        frac_base_scale=0.999,
    ),
    "int_blend": BlendMode(
        frac_blend,
        frac_a=False,
        frac_b=False,
        frac_base=True,
    ),
    "int_blend_relaxed": BlendMode(
        frac_blend,
        frac_a=False,
        frac_b=False,
        frac_base=True,
        frac_a_scale=0.999,
        frac_b_scale=0.999,
        frac_blended_scale=0.999,
        frac_base_scale=0.999,
    ),
    "covariance_blend": BlendMode(covariance_blend),
}
