# Credits:
#   Some blending, slice and filtering functions based on https://github.com/WASasquatch/FreeU_Advanced
from __future__ import annotations

import math
import os
from collections.abc import Callable, Sequence
from enum import auto
from functools import partial, partialmethod
from typing import Any, ClassVar, NamedTuple, Self, TypeVar

import kornia.filters as kf
import numpy as np
import torch
import torch.nn.functional as nnf
from torch import fft
from tqdm import tqdm

from . import wavelet_functions as wavef
from .hypercomplex import CayleyDicksonHypercomplex, CliffordHypercomplex, Hypercomplex
from .utils import Blenum, get_eps, pass_kwargs

OVERRIDE_NO_SCALE = "COMFYUI_BLEH_OVERRIDE_NO_SCALE" in os.environ
USE_ORIG_NORMALIZE = "COMFYUI_BLEH_ORIG_NORMALIZE" in os.environ


_T_MAYBE_BF = TypeVar("_T_MAYBE_BF", bound=Callable | None)


def get_blend_function(mode: _T_MAYBE_BF | str) -> _T_MAYBE_BF:
    if not isinstance(mode, str):
        return mode
    return BLENDING_MODES[mode]  # ty: ignore[invalid-return-type]


def redistribute_outliers(
    t: torch.Tensor,
    *,
    threshold: float = 2.0,
    threshold_neg: float | None = None,
    start_dim: int = 1,
    end_dim: int = -1,
    headroom_multiplier: float = 0.75,
    headroom_multiplier_neg: float | None = None,
    eps: float | None = None,
) -> torch.Tensor:
    if start_dim < 0:
        start_dim = t.ndim + start_dim
    orig_shape = t.shape
    eps = get_eps(ref=t, eps=eps)
    if threshold <= 0:
        raise ValueError("threshold must be a positive, non-zero value")
    if threshold_neg is None or threshold_neg >= 0:
        threshold_neg = -threshold
    if headroom_multiplier_neg is None:
        headroom_multiplier_neg = headroom_multiplier

    # Flatten the target dimensions to the end: shape becomes (Batch_Size, Features)
    t_flat = t.flatten(start_dim=start_dim, end_dim=end_dim).movedim(start_dim, -1)

    # 1. Start with a strictly clamped base tensor
    t_clamped = torch.clamp(t_flat, threshold_neg, threshold)

    t_signs = t_flat.signbit()
    excess = t_flat - t_clamped
    headroom = torch.where(
        t_signs,
        threshold_neg - t_clamped,
        threshold - t_clamped,
    ).masked_fill_(excess != 0, 0.0)

    total_headroom_pos = (
        headroom.clamp_min(0)
        .sum(dim=-1, keepdim=True)
        .mul_(headroom_multiplier)
        .clamp_min_(eps)
    )
    total_headroom_neg = (
        headroom.clamp_max(0)
        .sum(dim=-1, keepdim=True)
        .mul_(headroom_multiplier_neg)
        .clamp_max_(-eps)
    )
    factor_pos = (
        excess.clamp_min(0.0).sum(dim=-1, keepdim=True).div_(total_headroom_pos)
    )
    factor_neg = (
        excess.clamp_max_(0.0).sum(dim=-1, keepdim=True).div_(total_headroom_neg)
    )
    t_clamped += torch.where(t_signs, headroom * factor_neg, headroom * factor_pos)

    return t_clamped.movedim(-1, start_dim).reshape(orig_shape)


def normalize_orig(latent, target_min=None, target_max=None, **_unused_kwargs: dict):
    min_val = latent.min()
    max_val = latent.max()

    if target_min is None:
        target_min = min_val
    if target_max is None:
        target_max = max_val

    normalized = (latent - min_val) / (max_val - min_val)
    return normalized * (target_max - target_min) + target_min


class NormResult(NamedTuple):
    tensor: torch.Tensor
    scaler: torch.Tensor
    magnitude_mode: bool = True
    min_val: torch.Tensor | None = None

    @classmethod
    def normalize(
        cls,
        x: torch.Tensor,
        *,
        dim: int | tuple[int, ...] | None = None,
        magnitude_mode: bool = True,
        eps: float | None = None,
    ) -> Self:
        eps = get_eps(ref=x, eps=eps)
        if dim is None:
            dim = tuple(range(1 if x.ndim > 1 else 0, x.ndim))
        if magnitude_mode:
            xa = x.abs()
            peak = xa.amax(dim=dim, keepdim=True).clamp_min_(eps)
            xa /= peak
            return cls(tensor=xa, scaler=peak)
        min_val = x.amin(dim=dim, keepdim=True)
        min_diff = x - min_val
        spread = min_diff.amax(dim=dim, keepdim=True).clamp_min_(eps)
        result = min_diff.div_(spread)
        return cls(tensor=result, scaler=spread, min_val=min_val, magnitude_mode=False)

    def __call__(
        self,
        tensor: torch.Tensor,
        *,
        in_place: bool = False,
        ref: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.magnitude_mode:
            if ref is None:
                ref = self.scaler
            return tensor.mul_(ref) if in_place else tensor * ref
        result = tensor.mul_(self.scaler) if in_place else tensor * self.scaler
        return result if self.min_val is None else result.add_(self.min_val)


def normalize(
    latent: torch.Tensor,
    *,
    reference_latent: torch.Tensor | None = None,
    dim: int | tuple[int, ...] = (-3, -2, -1),
    target_min: float | torch.Tensor | None = None,
    target_max: float | torch.Tensor | None = None,
    abs_mode: bool = False,
    # Disabling this may produce incorrect results if you use a reference or set target_min.
    abs_shift_min: bool = False,
    # Uses the same value as abs_mode if unset.
    reference_abs_mode: bool | None = None,
    return_minmax: bool = False,
    eps: float | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    eps = get_eps(eps=eps, ref=latent)
    if abs_mode:
        latent = latent.abs()
    min_val = (
        latent.amin(dim=dim, keepdim=True) if not abs_mode or abs_shift_min else None
    )
    if reference_latent is not None and (target_min is None or target_max is None):
        if reference_abs_mode or (reference_abs_mode is None and abs_mode):
            reference_latent = reference_latent.abs().to(latent)
        if target_min is None:
            target_min = reference_latent.amin(dim=dim, keepdim=True)
        if target_max is None:
            target_max = reference_latent.amax(dim=dim, keepdim=True)
    if min_val is not None:
        normalized = latent.sub_(min_val) if abs_mode else latent - min_val
    max_val = normalized.amax(dim=dim, keepdim=True)
    if min_val is not None or abs_mode:
        normalized /= max_val.clamp_min_(eps)
    else:
        normalized = normalized / max_val.clamp_min_(eps)
    fast_path = (target_min is None and target_max is None) or (
        isinstance(target_min, float)
        and isinstance(target_max, float)
        and target_min == 0
        and target_max == 1
    )
    if not fast_path:
        target_min = 0.0 if target_min is None else target_min
        target_max = 1.0 if target_max is None else target_max
        normalized *= target_max - target_min
        if not isinstance(target_min, float) or target_min != 0:
            normalized += target_min
    return (normalized, min_val, max_val) if return_minmax else normalized


def normalize_std_mean(
    latent: torch.Tensor,
    *,
    reference_latent: torch.Tensor,
    dim: Sequence[int] = (-3, -2, -1),
    center_strength: float = 1.0,
    std_strength: float = 1.0,
    eps: float | None = None,
):
    if center_strength == 0 and std_strength == 0:
        return latent
    dim = tuple(dim)
    if center_strength != 0:
        mean_adjustment = latent.mean(
            dim=dim,
            keepdim=True,
        ).sub_(reference_latent.mean(dim=dim, keepdim=True))
        if center_strength != 1:
            mean_adjustment *= center_strength
        latent = latent - mean_adjustment
    if std_strength == 0:
        return latent
    eps = get_eps(ref=latent, eps=eps)
    std_ratio = latent.std(
        dim=dim,
        keepdim=True,
    ).div_(reference_latent.std(dim=dim, keepdim=True))
    if std_strength != 1:
        std_ratio **= std_strength
    std_ratio = std_ratio.clamp_min_(eps)
    return latent.div_(std_ratio) if center_strength != 0 else latent / std_ratio


if USE_ORIG_NORMALIZE:
    normalize = normalize_orig


def normalize_to_scale(
    latent: torch.Tensor,
    target_min: float,
    target_max: float,
    *,
    dim=(-3, -2, -1),
    eps: float = 1e-07,
) -> torch.Tensor:
    min_val, max_val = (
        latent.amin(dim=dim, keepdim=True),
        latent.amax(dim=dim, keepdim=True),
    )
    normalized = latent - min_val
    normalized /= (max_val - min_val).add_(eps)
    return (
        normalized.mul_(target_max - target_min)
        .add_(target_min)
        .clamp_(target_min, target_max)
    )


NORMALIZE_FUNCTIONS = {}


_T_CLAMPED = TypeVar("_T_CLAMPED", bound=torch.Tensor | float)


def soft_clamp(
    t: _T_CLAMPED,
    min_val: torch.Tensor | float | None = 0.0,
    max_val: torch.Tensor | float | None = 1.0,
    *,
    # We define stiffness as a multiplier (beta) for the softplus function.
    # Higher stiffness = sharper transition.
    stiffness: float = 1.0,
    safe: bool = True,
) -> _T_CLAMPED:
    if min_val is None and max_val is None:
        return t
    t_tensor = isinstance(t, torch.Tensor)
    orig_class = t.__class__
    if not t_tensor:
        t = torch.tensor(t, dtype=torch.float32, device="cpu")
    if stiffness < 1e-04:
        t = t.clamp(min_val, max_val)
        return t if t_tensor else orig_class(t)
    if min_val is not None and not isinstance(min_val, torch.Tensor):
        min_val = t.new_tensor(min_val)
    if max_val is not None and not isinstance(max_val, torch.Tensor):
        max_val = t.new_tensor(max_val)

    # Calculate how much we are exceeding the Max
    # softplus(beta * x) / beta
    upper_overshoot = (
        None
        if max_val is None
        else nnf.softplus((t - max_val).mul_(stiffness)).div_(-stiffness)
    )

    # Calculate how much we are falling short of the Min
    lower_undershoot = (
        None
        if min_val is None
        else nnf.softplus((min_val - t).mul_(stiffness)).div_(stiffness)
    )

    # Apply corrections:
    # Original - (Amount over max) + (Amount under min)
    result = t.clone if upper_overshoot is None else upper_overshoot.add_(t)
    if lower_undershoot is not None:
        result += lower_undershoot
    # t = upper_overshoot.add_(t).add_(lower_undershoot)
    t = result.clamp_(min_val, max_val) if safe else result
    return t if t_tensor else orig_class(t)


def force_gaussian_distribution(
    t: torch.Tensor,
    *,
    start_dim: int = 1,
    end_dim: int = -1,
    # Invert the argsorts, option for crazy people. Not recommended.
    invert1: bool = False,
    invert2: bool = False,
    eps: float = 1e-08,
) -> torch.Tensor:
    if start_dim < 0:
        start_dim = t.ndim + start_dim
    orig_shape = t.shape
    t_flat = t.flatten(start_dim=start_dim, end_dim=end_dim).movedim(start_dim, -1)

    # Get the rank of each element (0 to N-1)
    # Double argsort safely returns the rank of the original elements
    ranks = (
        t_flat.argsort(dim=-1, descending=invert1)
        .argsort(dim=-1, descending=invert2)
        .to(t)
    )

    # Map ranks to a uniform distribution (0.0 to 1.0 exclusive)
    # then to a Gaussian curve.
    factor = max(eps, t_flat.shape[-1] / 2)
    gaussian = ranks.div_(factor).add_(0.5 / factor - 1).erfinv_().mul_(2**0.5)

    return gaussian.movedim(-1, start_dim).reshape(orig_shape)


# Forces source to the distribution of reference.
def match_distribution(
    source: torch.Tensor,
    *,
    reference: torch.Tensor,
    start_dim: int = 1,
    end_dim: int = -1,
    # Invert the sorts, option for crazy people. Not recommended.
    invert1: bool = False,
    invert2: bool = False,
    invert3: bool = False,
) -> torch.Tensor:
    if source is reference:
        return source.clone()
    if start_dim < 0:
        start_dim = source.ndim + start_dim
    orig_shape = source.shape
    s_flat = source.flatten(
        start_dim=start_dim,
        end_dim=end_dim,
    ).movedim(start_dim, -1)
    r_flat = reference.flatten(
        start_dim=start_dim,
        end_dim=end_dim,
    ).movedim(start_dim, -1)

    r_sorted = r_flat.sort(dim=-1, descending=invert1).values
    s_ranks = s_flat.argsort(
        dim=-1,
        descending=invert2,
    ).argsort(dim=-1, descending=invert3)

    # 4. Give the source elements the values from the reference.
    return (
        r_sorted.gather(dim=-1, index=s_ranks)
        .movedim(-1, start_dim)
        .reshape(orig_shape)
    )


# Scales the source tensor to match the median and variance of the reference.
def robust_scale_match(
    source: torch.Tensor,
    *,
    reference: torch.Tensor | None = None,
    # Default MAD if the reference is not passed. Targets the Gaussian distribution.
    mad: float = 0.6745,
    start_dim: int = 1,
    end_dim: int = -1,
    # Sets the mean rather than the median.
    set_mean: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    if start_dim < 0:
        start_dim = source.ndim + start_dim
    orig_shape = source.shape
    source = source.flatten(start_dim=start_dim, end_dim=end_dim).movedim(start_dim, -1)
    # Find the median and spread (MAD) of the source
    src_sub_median = source - source.median(dim=-1, keepdim=True).values
    s_mad = (
        src_sub_median.abs()
        .median(
            dim=-1,
            keepdim=True,
        )
        .values.clamp_min_(eps)
    )

    source_adj = (
        source - source.mean(dim=-1, keepdim=True) if set_mean else src_sub_median
    )

    # If no reference, target a Standard Gaussian scale.
    # (A standard Gaussian has a median of 0 and a MAD of ~0.6745)
    if reference is None:
        mad = min(-eps, mad) if mad < 0 else max(eps, mad)
        return (
            source_adj.mul_(s_mad.reciprocal_().mul_(mad))
            .movedim(-1, start_dim)
            .reshape(orig_shape)
        )
    reference = reference.flatten(
        start_dim=start_dim,
        end_dim=end_dim,
    ).movedim(start_dim, -1)

    # Find the reference median and spread
    r_median = reference.median(dim=-1, keepdim=True).values
    r_mad = (reference - r_median).abs_().median(dim=-1, keepdim=True).values

    output_mean = reference.mean(dim=-1, keepdim=True) if set_mean else r_median

    # Stretch the source to match the reference
    return (
        source_adj.mul_(r_mad.div_(s_mad))
        .add_(output_mean)
        .movedim(-1, start_dim)
        .reshape(orig_shape)
    )


class MatchDistroQuantiles:
    # Not recommended: geometric, poisson, vonmises
    SUPPORTED_DISTRIBUTIONS = frozenset(
        (
            "beta",
            "cauchy",
            "exponential",
            "fisher_snedecor",
            "frechet",
            "gamma",
            "gaussian",
            "geometric",
            "gumbel",
            "inverse_gamma",
            "kumaraswamy",
            "laplacian",
            "log_logistic",
            "log_normal",
            "logistic",
            "normal",
            "pareto",
            "poisson",
            "rayleigh",
            "studentt",
            "truncated_normal",
            "uniform",
            "vonmises",
            "weibull",
        ),
    )

    @classmethod
    def get_beta_quantiles(
        cls,
        quantiles: torch.Tensor,
        *,
        a: float = 1.0,
        b: float = 1.0,
    ) -> torch.Tensor:
        z = quantiles.erfinv().mul_(2**0.5)

        sum_ab = a + b
        axb = a * b
        mean = a / sum_ab
        var = axb / (sum_ab**2 * (sum_ab + 1))
        std = var**0.5

        # Cornish-Fisher skewness correction
        skew = (2.0 * (b - a) * math.sqrt(sum_ab + 1)) / ((sum_ab + 2) * math.sqrt(axb))
        w = (z**2).sub_(1.0).mul_(skew / 6.0).add_(z)

        return w.mul_(std).add_(mean).clamp_(0.0, 1.0)

    @classmethod
    def get_cauchy_quantiles(
        cls,
        quantiles: torch.Tensor,
        *,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> torch.Tensor:
        return (quantiles - 0.5).mul_(torch.pi).tan_().mul_(scale).add_(loc)

    @classmethod
    def get_exponential_quantiles(
        cls,
        quantiles: torch.Tensor,
        *,
        rate: float = 1.0,
    ) -> torch.Tensor:
        return quantiles.neg().log1p_().neg_().div_(rate)

    @classmethod
    def get_fisher_snedecor_quantiles(
        cls,
        quantiles: torch.Tensor,
        *,
        df1: float = 2.0,
        df2: float = 2.0,
        eps: float = 1e-08,
    ) -> torch.Tensor:
        z = quantiles.erfinv().mul_(2**0.5)
        # Paulson approximation for F-distribution
        t1 = 2.0 / (9.0 * df1)
        t2 = 2.0 / (9.0 * df2)

        num = 1.0 - t2
        # Use clamp_min to prevent negative values in the square root at extreme tails
        denom = (
            (t1 + t2 * (1.0 - t1) ** 2 - t1 * t2 * z.pow(2))
            .clamp_min_(eps)
            .sqrt_()
            .mul_(z)
            .neg_()
            .add_(1.0 - t1)
        )

        return (num / denom).pow_(3)

    @classmethod
    def get_frechet_quantiles(
        cls,
        quantiles: torch.Tensor,
        *,
        loc: float = 0.0,
        scale: float = 1.0,
        shape: float = 2.0,
    ) -> torch.Tensor:
        # Inverse CDF: loc + scale * (-log(u))^(-1/shape)
        return (
            quantiles.log().neg_().pow_(-1.0 / max(1e-08, shape)).mul_(scale).add_(loc)
        )

    @classmethod
    def get_gamma_quantiles(
        cls,
        quantiles: torch.Tensor,
        *,
        shape: float = 1.0,
        scale: float = 1.0,
    ) -> torch.Tensor:
        z = quantiles.erfinv().mul_(2**0.5)
        # Wilson-Hilferty approximation
        d = 1.0 / (9.0 * shape)
        val = (z.mul(d**0.5).add_(1.0 - d)).pow_(3)
        return val.mul_(shape * scale)

    @classmethod
    def get_geometric_quantiles(
        cls,
        quantiles: torch.Tensor,
        *,
        p: float = 0.5,
    ) -> torch.Tensor:
        # Continuous equivalent of Geometric distribution
        # Warning: May cause step-like artifacts if mapped to discrete targets
        denom = math.log(1.0 - p)
        return quantiles.neg().log1p_().div_(denom)

    @classmethod
    def get_gaussian_quantiles(cls, quantiles: torch.Tensor) -> torch.Tensor:
        return quantiles.erfinv().mul_(2**0.5)

    get_normal_quantiles = get_gaussian_quantiles

    @classmethod
    def get_gumbel_quantiles(
        cls,
        quantiles: torch.Tensor,
        *,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> torch.Tensor:
        return quantiles.log().neg_().log_().mul_(-scale).add_(loc)

    @classmethod
    def get_inverse_gamma_quantiles(
        cls,
        quantiles: torch.Tensor,
        *,
        shape: float = 1.0,
        scale: float = 1.0,
        gamma_scale: float = 1.0,
    ) -> torch.Tensor:
        # Inv-Gamma(shape, scale) quantile is scale / Gamma(shape, 1) quantile at (1 - p)
        gamma_q = cls.get_gamma_quantiles(
            1.0 - quantiles,
            shape=shape,
            scale=gamma_scale,
        )
        return gamma_q.reciprocal_().mul_(scale)

    @classmethod
    def get_kumaraswamy_quantiles(
        cls,
        quantiles: torch.Tensor,
        *,
        a: float = 1.0,
        b: float = 1.0,
    ) -> torch.Tensor:
        return (1.0 - (1.0 - quantiles).pow_(1.0 / b)).pow_(1.0 / a)

    @classmethod
    def get_laplacian_quantiles(
        cls,
        quantiles: torch.Tensor,
        *,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> torch.Tensor:
        diff = quantiles - 0.5
        return diff.abs().mul_(-2.0).log1p_().mul_(diff.sign_().mul_(-scale)).add_(loc)

    @classmethod
    def get_log_logistic_quantiles(
        cls,
        quantiles: torch.Tensor,
        *,
        alpha: float = 1.0,  # Scale parameter
        beta: float = 2.0,
    ) -> torch.Tensor:
        # Inverse CDF: alpha * (u / (1 - u))^(1 / beta)
        odds = quantiles.div(quantiles.neg().add(1.0))
        return odds.pow_(1.0 / beta).mul_(alpha)

    @classmethod
    def get_log_normal_quantiles(
        cls,
        quantiles: torch.Tensor,
        *,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> torch.Tensor:
        normal_q = quantiles.erfinv().mul_(2**0.5)
        return normal_q.mul_(scale).add_(loc).exp_()

    @classmethod
    def get_logistic_quantiles(cls, quantiles: torch.Tensor) -> torch.Tensor:
        return quantiles.logit()

    @classmethod
    def get_pareto_quantiles(
        cls,
        quantiles: torch.Tensor,
        *,
        scale: float = 1.0,
        alpha: float = 1.0,
    ) -> torch.Tensor:
        return (1.0 - quantiles).pow_(-1.0 / alpha).mul_(scale)

    @classmethod
    def get_poisson_quantiles(
        cls,
        quantiles: torch.Tensor,
        *,
        rate: float = 1.0,
    ) -> torch.Tensor:
        # Cornish-Fisher expansion of the Poisson distribution
        # Warning: For rate < 5.0, approximation accuracy degrades at extreme tails
        z = quantiles.erfinv().mul_(2**0.5)
        std = rate**0.5
        skew = 1.0 / std
        w = z.pow(2).sub_(1.0).mul_(skew / 6.0).add_(z)
        return w.mul_(std).add_(rate).clamp_min_(0.0)

    @classmethod
    def get_rayleigh_quantiles(
        cls,
        quantiles: torch.Tensor,
        *,
        scale: float = 1.0,  # Mode of the distribution
    ) -> torch.Tensor:
        # Inverse CDF: scale * sqrt(-2 * log(1 - u))
        return quantiles.neg().log1p_().neg_().mul_(2.0).sqrt_().mul_(scale)

    @classmethod
    def get_studentt_quantiles(
        cls,
        quantiles: torch.Tensor,
        *,
        df: float = 3.0,
    ) -> torch.Tensor:
        z = quantiles.erfinv().mul_(2**0.5)
        # 2nd-order Hill-Davis approximation
        term1 = (z**3).add_(z).div_(4.0 * df)
        term2 = (
            (z**5)
            .mul_(5.0)
            .add_(z.pow(3).mul_(16.0).add_(z.mul(3.0)))
            .div_(96.0 * (df**2))
        )
        return z.add(term1).add_(term2)

    @classmethod
    def get_truncated_normal_quantiles(
        cls,
        quantiles: torch.Tensor,
        *,
        threshold: float = 2.0,  # Strict boundary limit
    ) -> torch.Tensor:
        # 1. Calculate the CDF values for the truncation boundaries [-threshold, threshold]
        # Standard normal CDF: 0.5 * (1 + erf(x / sqrt(2)))
        two_sq = 2**0.5
        alpha, beta = (
            quantiles.new_tensor((-threshold / two_sq, threshold / two_sq))
            .erf_()
            .mul_(0.5)
            .add_(0.5)
        )

        # 2. Scale our [0, 1] quantiles to fall strictly within [alpha, beta]
        scaled_quantiles = quantiles.mul(beta - alpha).add_(alpha)

        # 3. Project back using the standard Normal inverse CDF (erfinv)
        return scaled_quantiles.mul_(2.0).sub_(1.0).erfinv_().mul_(two_sq)

    @classmethod
    def get_uniform_quantiles(
        cls,
        quantiles: torch.Tensor,
        *,
        low: float = 0.0,
        high: float = 1.0,
    ) -> torch.Tensor:
        return (
            quantiles.clone()
            if high == 1 and low == 0
            else (quantiles * (high - low)).add_(low)
        )

    @classmethod
    def get_vonmises_quantiles(
        cls,
        quantiles: torch.Tensor,
        *,
        loc: float = 0.0,
        kappa: float = 1.0,
    ) -> torch.Tensor:
        # Blends smoothly between the Uniform [-pi, pi] (low kappa)
        # and Normal [loc, 1/sqrt(kappa)] (high kappa) regimes
        # Warning: Quantile matching may create boundary artifacts at the wrapping limit (-pi/pi)
        z = quantiles.erfinv().mul_(2**0.5)

        q_unif = (quantiles - 0.5).mul_(2.0 * torch.pi)
        q_norm = z.div_(kappa**0.5)

        weight = math.exp(-kappa) if kappa < 20.0 else 0.0
        val = q_unif.mul_(weight).add_(q_norm.mul_(1.0 - weight)).add_(loc)

        # Wrap smoothly to [-pi, pi]
        return (val + torch.pi).remainder_(2.0 * torch.pi).sub_(torch.pi)

    @classmethod
    def get_weibull_quantiles(
        cls,
        quantiles: torch.Tensor,
        *,
        scale: float = 1.0,
        concentration: float = 1.0,
    ) -> torch.Tensor:
        return quantiles.neg().log1p_().neg_().pow_(1.0 / concentration).mul_(scale)

    @classmethod
    def get_distro_quantiles(
        cls,
        name: str,
        *,
        # The following three parameters are only used if quantiles is not supplied.
        n_quantiles: int = 256,
        q_lo: float = 0.0,
        q_hi: float = 1.0,
        quantiles: torch.Tensor | tuple[float, ...] | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        work_dtype: torch.dtype | None = torch.float64,
        centered: bool = False,
        eps: float = 1e-08,
        **kwargs: Any,
    ) -> torch.Tensor:
        work_dtype = work_dtype or dtype
        name = name.strip().lower()
        if name not in cls.SUPPORTED_DISTRIBUTIONS:
            pretty_distros = ", ".join(sorted(cls.SUPPORTED_DISTRIBUTIONS))
            errstr = f"Unknown distribution '{name}', supported distributions: {pretty_distros}"
            raise ValueError(errstr)
        qhandler = getattr(cls, f"get_{name}_quantiles")
        if isinstance(quantiles, tuple):
            quantiles = torch.tensor(quantiles, device=device, dtype=work_dtype)
        elif isinstance(quantiles, torch.Tensor):
            quantiles = quantiles.to(device=device, dtype=work_dtype)
        else:
            quantiles = torch.linspace(
                q_lo,
                q_hi,
                steps=n_quantiles,
                device=device,
                dtype=work_dtype,
            )
        quantiles = quantiles.clamp(eps, 1.0 - eps)
        result = qhandler(quantiles=quantiles, **kwargs)
        if centered:
            result -= result.mean(dim=-1, keepdim=True)
        return result.to(dtype=dtype)

    @classmethod
    def project_to_quantiles(
        cls,
        t: torch.Tensor,
        *,
        distribution_name: str = "uniform",
        centered: bool = True,
        start_dim: int = 1,
        end_dim: int = -1,
        work_dtype: torch.dtype | None = torch.float64,
        eps: float = 1e-08,
    ) -> torch.Tensor:
        if start_dim < 0:
            start_dim = t.ndim + start_dim
        if end_dim < 0:
            end_dim = t.ndim + end_dim

        t_projected = (
            t.flatten(start_dim=start_dim, end_dim=end_dim)
            .movedim(start_dim, -1)
            .argsort(dim=-1)
            .argsort(dim=-1)
            .to(dtype=t.dtype)
        ).add_(0.5)
        if t_projected.shape[-1] > 1:
            t_projected /= t_projected.shape[-1]
        if distribution_name != "uniform":
            t_projected = cls.get_distro_quantiles(
                distribution_name,
                quantiles=t_projected,
                centered=centered,
                dtype=t.dtype,
                work_dtype=work_dtype,
                eps=eps,
            )
        return t_projected.movedim(-1, start_dim).reshape(t.shape)

    @staticmethod
    def map_quantiles(
        *,
        # Must be pre-flattened, the last dimension is used for quantiles.
        source: torch.Tensor,
        # q_src/ref can be a 1D list of quantiles or have an optional
        # batch dimension.
        q_src: torch.Tensor,
        q_ref: torch.Tensor,
        blend_function: Callable = torch.lerp,
        eps: float = 1e-08,
    ) -> torch.Tensor:
        orig_shape = source.shape
        if source.ndim < 2:
            source = source.view(1, -1)
        elif source.ndim > 2:
            source = source.reshape(-1, source.shape[-1])
        batch_size = source.shape[0]

        q_src, q_ref = (
            qt.reshape(1, -1).expand(batch_size, -1)
            if qt.ndim < 2
            else qt.reshape(-1, qt.shape[-1])
            for qt in (q_src, q_ref)
        )

        num_quantiles = q_src.shape[-1]

        # 1. Locate the quantile bins for each element in the source
        indices = torch.searchsorted(q_src, source).clamp_(1, num_quantiles - 1)
        indices_offset = indices - 1

        # 2. Gather boundary values
        x0 = torch.gather(q_src, dim=-1, index=indices_offset)
        x1 = torch.gather(q_src, dim=-1, index=indices)

        y0 = torch.gather(q_ref, dim=-1, index=indices_offset)
        y1 = torch.gather(q_ref, dim=-1, index=indices)

        # 3. Piecewise linear interpolation
        denom = x1 - x0
        denom = torch.where(denom == 0.0, eps, denom)
        weight = (source - x0) / denom

        return blend_function(y0, y1, weight).reshape(orig_shape)

    @classmethod
    def match_quantiles(
        cls,
        source: torch.Tensor,
        *,
        reference: torch.Tensor | None = None,
        # Name and number of points only used if the reference is None.
        distribution_name: str = "gaussian",
        n_quantiles: int = 256,
        q_lo: float = 0.0,
        q_hi: float = 1.0,
        abs_mode: bool = True,
        centered: bool = True,
        # Only applies when centering.
        restore_mean: bool = True,
        start_dim: int = 1,
        end_dim: int = -1,
        blend_mode: str | Callable = torch.lerp,
        eps: float = 1e-08,
        **kwargs: Any,
    ) -> torch.Tensor:
        if start_dim < 0:
            start_dim = source.ndim + start_dim
        if end_dim < 0:
            end_dim = source.ndim + end_dim
        orig_dtype = source.dtype
        if orig_dtype not in {torch.float32, torch.float64}:
            source = source.to(dtype=torch.float32)
        centered = centered or abs_mode
        kwargs = pass_kwargs(kwargs)
        blend_function = (
            BLENDING_MODES[blend_mode] if isinstance(blend_mode, str) else blend_mode
        )
        dims_size = math.prod(source.shape[start_dim : end_dim + 1])
        n_quantiles = min(dims_size, n_quantiles)
        probs = torch.linspace(
            q_lo,
            q_hi,
            n_quantiles,
            device=source.device,
            dtype=source.dtype,
        )
        if reference is None:
            if abs_mode:
                q_lo = 0.5 + q_lo * 0.5
                q_hi = 0.5 + q_hi * 0.5
            q_ref = cls.get_distro_quantiles(
                name=distribution_name,
                n_quantiles=n_quantiles,
                q_lo=q_lo,
                q_hi=q_hi,
                centered=centered and not abs_mode,
                device=source.device,
                dtype=source.dtype,
                **kwargs,
            )
        else:
            reference = (
                reference.to(dtype=source.dtype)
                .flatten(
                    start_dim=start_dim,
                    end_dim=end_dim,
                )
                .movedim(start_dim, -1)
            )
            if abs_mode:
                reference = (reference - reference.mean(dim=-1, keepdim=True)).abs_()
            q_ref = torch.quantile(reference, probs, dim=-1).movedim(0, -1)
            if centered and not abs_mode:
                q_ref -= q_ref.mean(dim=-1, keepdim=True)
        source_working = source.flatten(
            start_dim=start_dim,
            end_dim=end_dim,
        ).movedim(start_dim, -1)
        if centered:
            source_mean = source_working.mean(dim=-1, keepdim=True)
            source_working = source_working - source_mean
        else:
            source_mean = None
        if abs_mode:
            source_sign = source_working
            source_working = source_working.abs()
        q_src = torch.quantile(source_working, probs, dim=-1).movedim(0, -1)
        # tqdm.write(
        #     f"QMAP: sd={start_dim}, ed={end_dim}, source={source.shape} ({source_working.shape}), q_src={q_src.shape}, q_ref={q_ref.shape}, qs_values={q_src}, qr_values={q_ref}",
        # )
        mapped = cls.map_quantiles(
            source=source_working,
            q_src=q_src,
            q_ref=q_ref,
            blend_function=blend_function,
            eps=eps,
        )
        if abs_mode:
            mapped = mapped.copysign_(source_sign)
        if restore_mean and source_mean is not None:
            mapped += source_mean
        return mapped.movedim(-1, start_dim).to(dtype=orig_dtype).reshape(source.shape)


# Output should be the parallel part of b.
def ortho_projection(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    dim: Sequence[int] | int | None = None,
    keepdim: bool = True,
    eps: float = 1e-08,
) -> torch.Tensor:
    dims = tuple(
        range(0 if a.ndim < 1 else 1, a.ndim)
        if dim is None
        else (dim if isinstance(dim, Sequence) else (dim,)),
    )
    dot_ab = (a * b).sum(dim=dims, keepdim=keepdim)
    dot_aa = a.square().sum(dim=dims, keepdim=keepdim).clamp_min_(eps)
    return dot_ab.div_(dot_aa) * a


def hslerp(a, b, t):
    if a.shape != b.shape:
        raise ValueError("Input tensors a and b must have the same shape.")

    num_channels = a.size(1)

    interpolation_tensor = torch.zeros(
        1,
        num_channels,
        1,
        1,
        device=a.device,
        dtype=a.dtype,
    )
    interpolation_tensor[0, 0, 0, 0] = 1.0 if t < 0.5 else -1.0

    result = (1 - t) * a + t * b
    result += (
        torch.linalg.vector_norm(b - a, dim=1, keepdim=True) / 6
    ) * interpolation_tensor

    return result


# This may be far from correct.
def hslerp_alt(a, b, t):
    if a.shape != b.shape:
        raise ValueError("Input tensors a and b must have the same shape.")
    interp = torch.zeros(
        1,
        a.size(1),
        device=a.device,
        dtype=a.dtype,
    )
    interp[0, 0] = 1.0
    result = (1 - t) * a + t * b
    norm = (torch.linalg.vector_norm(b - a, dim=1, keepdim=True) / 6) * interp
    norm[t.broadcast_to(norm.shape) < 0.5] *= -1
    return result.add_(norm)


# This should be more correct but the results are worse. :(
def hslerp_alt2(a, b, t, *, sign_order=(1.0, -1.0), sign_threshold=0.5):
    if a.shape != b.shape:
        raise ValueError("Input tensors a and b must have the same shape.")
    t_expanded = t.broadcast_to(a.shape[-2:])
    while t_expanded.ndim < a.ndim:
        t_expanded = t_expanded.unsqueeze(0)
    return (
        ((1 - t) * a)
        .add_(t * b)
        .add_(
            torch.linalg.vector_norm(b - a, dim=1, keepdim=True).div_(6)
            * torch.where(t_expanded.abs() < sign_threshold, *sign_order),
        )
    )


# Copied from ComfyUI
def slerp_orig(b1, b2, r):
    c = b1.shape[-1]

    # norms
    b1_norms = torch.linalg.vector_norm(b1, dim=-1, keepdim=True)
    b2_norms = torch.linalg.vector_norm(b2, dim=-1, keepdim=True)

    # normalize
    b1_normalized = b1 / b1_norms
    b2_normalized = b2 / b2_norms

    # zero when norms are zero
    b1_normalized[b1_norms.expand(-1, c) == 0.0] = 0.0
    b2_normalized[b2_norms.expand(-1, c) == 0.0] = 0.0

    # slerp
    dot = (b1_normalized * b2_normalized).sum(1)
    omega = torch.acos(dot)
    so = torch.sin(omega)

    # technically not mathematically correct, but more pleasing?
    res = (torch.sin((1.0 - r.squeeze(1)) * omega) / so).unsqueeze(
        1,
    ) * b1_normalized + (torch.sin(r.squeeze(1) * omega) / so).unsqueeze(
        1,
    ) * b2_normalized
    res *= (b1_norms * (1.0 - r) + b2_norms * r).expand(-1, c)

    # edge cases for same or polar opposites
    res[dot > 1 - 1e-5] = b1[dot > 1 - 1e-5]
    res[dot < 1e-5 - 1] = (b1 * (1.0 - r) + b2 * r)[dot < 1e-5 - 1]
    return res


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
    _BACKENDS = {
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
            errstr = f"Bad cosine similarity blend backend {backend}, must be one of {tuple(COSINE_SIMILARITY_BLEND_BACKENDS)}"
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


# Computes the matrix logarithm using complex eigendecomposition.
# Safe for batched Rotation matrices (Vh) and Covariance matrices.
# Matrice must be diagonalizable.
def matrix_log(
    m: torch.Tensor,
    *,
    eps: float = 1e-06,
    ieps: complex = 1e-08j,
    dtype: torch.dtype | None = torch.complex128,
    keep_dtype: bool = True,
) -> torch.Tensor:
    if m.ndim not in {2, 3} or m.shape[-2] != m.shape[-1]:
        raise ValueError("matrix_log only supports diagonalizable square matrices")
    # 1. Add a tiny diagonal epsilon to prevent singular matrix errors / log(0)
    eye = torch.eye(
        m.shape[-1],
        device=m.device,
        dtype=m.dtype if dtype is None else dtype,
    ).mul_(eps)
    m_safe = m.to(dtype=eye.dtype) + eye

    # 2. Eigendecomposition
    # L = Eigenvalues, V = Eigenvectors
    el, ev = torch.linalg.eig(m_safe)

    # 3. Take the natural logarithm of the complex eigenvalues
    # With a tiny complex epsilon to prevent log(0+0j) NaNs
    log_l = el.add_(ieps).log_()

    # 4. Reconstruct the matrix: V @ diag(log_L) @ V^-1
    v_inv = torch.linalg.solve(
        ev,
        torch.eye(ev.shape[-1], device=ev.device, dtype=ev.dtype),
    )
    log_m = (ev * log_l.unsqueeze(-2)) @ v_inv

    # 5. The result should be purely real (the imaginary parts cancel out to ~0)
    return log_m.real if keep_dtype else log_m.real.to(dtype=m.dtype)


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
    phase_blend_mode: str | Callable = sp_circular_interpolation,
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
            ref_blend_function = (
                BLENDING_MODES[reference_blend_mode]
                if isinstance(reference_blend_mode, str)
                else reference_blend_mode
            )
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


def topk_blend(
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
            else (
                BLENDING_MODES[offset_blend_mode]
                if isinstance(offset_blend_mode, str)
                else offset_blend_mode
            )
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


EaseFunction = Callable[[torch.Tensor], torch.Tensor]


class Easing:
    @staticmethod
    def ease_linear(p: torch.Tensor, *, clone: bool = True) -> torch.Tensor:
        return p.clone() if clone else p

    _identity = partial(ease_linear, clone=False)

    @staticmethod
    def _pow_ease(
        p: torch.Tensor,
        *,
        fun: EaseFunction = _identity,
        input_power: float = 1.0,
        output_power: float = 1.0,
        inplace: bool = False,
        safe: bool = True,
    ) -> torch.Tensor:
        if input_power != 1:
            if safe:
                p = p.abs().pow_(input_power).copysign_(p)
            else:
                p = p.pow_(input_power) if inplace else p**input_power
        p = fun(p)
        if output_power == 1:
            return p
        return p.abs().pow_(output_power).copysign_(p) if safe else p.pow_(output_power)

    @staticmethod
    def _clamp_ease(
        p: torch.Tensor,
        *,
        fun: EaseFunction = _identity,
        min_val: float = 0.0,
        max_val: float = 1.0,
    ) -> torch.Tensor:
        return fun(p).clamp_(min_val, max_val)

    @staticmethod
    def _scale_ease(
        p: torch.Tensor,
        *,
        fun: EaseFunction = _identity,
        spread: float,
        scale_min: float = 0.0,
    ) -> torch.Tensor:
        p = fun(p)
        if scale_min == 0 and spread == 1:
            return p
        if spread != 1:
            p *= spread
        if scale_min != 0:
            p += scale_min
        return p

    @staticmethod
    def _window_ease(
        p: torch.Tensor,
        *,
        fun: EaseFunction = _identity,
        p_min: float = 0.0,
        p_max: float = 1.0,
    ) -> torch.Tensor:
        if p_min == 0.0 and p_max == 1.0:
            return fun(p)
        # Map [0, 1] -> [p_min, p_max]
        return fun((p * (p_max - p_min)).add_(p_min))

    @staticmethod
    def _invert_ease(p: torch.Tensor, *, fun: EaseFunction = _identity) -> torch.Tensor:
        temp = fun(p)
        return torch.sub(1.0, temp, out=temp)

    @staticmethod
    def _flip_ease(p: torch.Tensor, *, fun: EaseFunction = _identity) -> torch.Tensor:
        return fun(1.0 - p)

    @staticmethod
    def _ease_margin(
        p: torch.Tensor,
        *,
        fun: EaseFunction = _identity,
        multiplier: float,
        offset: float,
    ) -> torch.Tensor:
        return fun((p - offset).mul_(multiplier).clamp_(0.0, 1.0))

    @staticmethod
    def ease_cosine(p: torch.Tensor) -> torch.Tensor:
        temp = (p * torch.pi).cos_().mul_(0.5)
        return torch.sub(0.5, temp, out=temp)

    @staticmethod
    def ease_smoothstep(p: torch.Tensor) -> torch.Tensor:
        return (p**2).mul_((p * -2.0).add_(3.0))

    @staticmethod
    def ease_smootherstep(p: torch.Tensor) -> torch.Tensor:
        return (p**3).mul_((p * ((p * 6.0).sub_(15.0))).add_(10.0))

    @staticmethod
    def ease_poly_smoothstep(
        p: torch.Tensor,
        *,
        power: float = 2.0,
    ) -> torch.Tensor:
        # Generalized smoothstep family: (n + 1) * p^n - n * p^(n + 1)
        # Factored: p^n * ((n + 1) - n * p)
        # n = 2 is standard smoothstep (3p^2 - 2p^3)
        # n = 3, 4, 5... creates progressively sharper center transitions with flatter shelves.
        # Horner's form: p^n * (f2 - f1 * p)
        return (p**power).mul_((p * -power).add_(power + 1.0))

    @staticmethod
    def ease_poly_smootherstep(p: torch.Tensor, *, power: float = 3.0) -> torch.Tensor:
        # Parametric Perlin Smootherstep (C2 continuity). Default n=3.0 produces Perlin's 10p^3 - 15p^4 + 6p^5.
        # Factored to Horner form: p^n * (c1 - c2*p + c3*p^2)
        powerp1, powerp2 = power + 1.0, power + 2.0
        c1 = powerp1 * powerp2 * 0.5
        c2 = power * powerp2
        c3 = power * powerp1 * 0.5
        inner = (p * c3).sub_(c2)
        inner = (p * inner).add_(c1)
        return (p**power).mul_(inner)

    @staticmethod
    def ease_poly_smootheststep(p: torch.Tensor, *, power: float = 4.0) -> torch.Tensor:
        # Parametric Order 3 Smoothest-step (C3 continuity).
        # Default n=4.0 produces 35p^4 - 84p^5 + 70p^6 - 20p^7.
        # Factored to Horner form: p^n * (c1 - c2*p + c3*p^2 - c4*p^3)
        powerp1, powerp2, powerp3 = power + 1.0, power + 2.0, power + 3.0
        c1 = (powerp1 * powerp2 * powerp3) / 6.0
        c2 = (power * powerp2 * powerp3) * 0.5
        c3 = (power * powerp1 * powerp3) * 0.5
        c4 = (power * powerp1 * powerp2) / -6.0

        inner = (p * c4).add_(c3)
        inner = (p * inner).sub_(c2)
        inner = (p * inner).add_(c1)
        return (p**power).mul_(inner)

    @staticmethod
    def ease_sine_in(p: torch.Tensor) -> torch.Tensor:
        temp = (p * (torch.pi * 0.5)).cos_()
        return torch.sub(1.0, temp, out=temp)

    @staticmethod
    def ease_sine_out(p: torch.Tensor) -> torch.Tensor:
        return (p * (torch.pi * 0.5)).sin_()

    ease_step_low = staticmethod(torch.zeros_like)
    ease_step_high = staticmethod(torch.ones_like)

    @staticmethod
    def ease_step_mid(p: torch.Tensor, *, threshold: float = 0.5) -> torch.Tensor:
        return torch.ge(p, threshold, out=torch.empty_like(p))

    @staticmethod
    def ease_softsign(p: torch.Tensor, k: float = 2.0) -> torch.Tensor:
        # Responsive at low values, soft roll-off near 1.0.
        return (p * (1.0 + k)).div_((p * k).add_(1.0))

    @classmethod
    def make_margin_ease(
        cls,
        *,
        # End margin if set, otherwise mid margin.
        end_margin: bool,
        margin: float = 0.10,
        fun: EaseFunction | str | None = None,
    ) -> EaseFunction:
        if isinstance(fun, str):
            fun = getattr(cls, f"ease_{fun}")
        else:
            fun = fun or cls.ease_smoothstep
        if margin <= 0:
            return fun
        if end_margin:
            multiplier = 1.0 / margin
            offset = 1.0 - margin
        else:
            half_w = margin * 0.5
            multiplier = 1.0 / margin
            offset = 0.5 - half_w
        return partial(
            cls._ease_margin,
            fun=fun,
            multiplier=multiplier,
            offset=offset,
        )

    @staticmethod
    def make_distro_easer(
        mode: Callable[[torch.Tensor], torch.Tensor] | str,
        *,
        # Window input to avoid infinite tails
        # For symmetric distributions (Gaussian, Cauchy): (0.01, 0.99)
        # For one-sided distributions (Exponential, Geometric): (0.0, 0.98)
        p_min: float = 0.01,
        p_max: float = 0.99,
        quantile_class: type | None = MatchDistroQuantiles,
        in_place: bool = False,
        eps: float = 1e-08,
        fun: EaseFunction | None,
        # Only applies if fun is set.
        apply_before: bool = False,
        apply_after: bool = False,
        **kwargs: Any,
    ) -> EaseFunction:
        if fun is not None and not (apply_before or apply_after):
            raise ValueError(
                "When fun is supplied one of apply_before/after must be enabled",
            )
        if isinstance(mode, str):
            qf = getattr(quantile_class, f"get_{mode}_quantiles", None)
            if qf is None:
                errstr = f"Unknown distribution {mode}"
                raise ValueError(errstr)
        else:
            qf = mode
        qf = partial(qf, **kwargs)
        # 1. Precalculate normalization bounds using dummy floats
        y_min, y_max = qf(
            torch.tensor((p_min, p_max), dtype=torch.float64, device="cpu"),
        ).tolist()

        y_spread = max(eps, y_max - y_min)
        p_spread = p_max - p_min

        def ease(p: torch.Tensor, *, in_place: bool = False) -> torch.Tensor:
            # Window p into safe range [p_min, p_max]
            safe_p = (p.mul_ if in_place else p.mul)(p_spread).add_(p_min)
            # Evaluate distribution quantile
            raw_curve = qf(safe_p)
            # Normalize output back to [0.0, 1.0]
            return raw_curve.sub_(y_min).div_(y_spread)

        if fun is None:
            return ease

        def wrapped_ease(p: torch.Tensor) -> torch.Tensor:
            if apply_before:
                p = ease(p, in_place=in_place)
            p = fun(p)
            return ease(p, in_place=True) if apply_after else p

        return wrapped_ease

    @classmethod
    def plot(cls, x: torch.Tensor | None, *args: dict) -> None:
        import matplotlib.pyplot as plt  # noqa: PLC0415

        if x is None:
            x = torch.linspace(0, 1, 501, dtype=torch.float64, device="cpu")
            x = torch.cat((x, x.flip(-1)[1:]), dim=-1)
        _fig, ax = plt.subplots(figsize=(20.0, 15.0), layout="constrained")
        for idx, arg_ in enumerate(args):
            arg = arg_.copy()
            label = arg.pop("label", f"item {idx}")
            x_e = cls.get_ease_function(**arg)(x).numpy()
            ax.plot(x_e, label=label)
        plt.legend()
        plt.show(block=True)

    @staticmethod
    def _evaluate_ops(
        p: torch.Tensor, *, ops: tuple[EaseFunction, ...] = ()
    ) -> torch.Tensor:
        for op in ops:
            p = op(p)
        return p

    @classmethod
    @classmethod
    def get_ease_function_flex(
        cls,
        *,
        indexes: int | tuple[int, ...] | None,
        outer_prefix: str = "",
        **kwargs: Any,
    ):
        if indexes is None:
            indexes = 999999
        op_map = {
            "clamp": cls._clamp_ease,
            "cosine": cls.ease_cosine,
            "distro": cls.make_distro_easer,
            "flip": cls._flip_ease,
            "invert": cls._invert_ease,
            "linear": cls.ease_linear,
            "margin": cls.make_margin_ease,
            "poly_smootherstep": cls.ease_poly_smootherstep,
            "poly_smoothstep": cls.ease_poly_smoothstep,
            "poly_smoothstepest": cls.ease_poly_smootheststep,
            "pow": cls._pow_ease,
            "scale": cls._scale_ease,
            "sine_in": cls.ease_sine_in,
            "sine_out": cls.ease_sine_out,
            "smootherstep": cls.ease_smootherstep,
            "smoothstep": cls.ease_smoothstep,
            "softsign": cls.ease_softsign,
            "step_high": cls.ease_step_high,
            "step_low": cls.ease_step_low,
            "step_mid": cls.ease_step_mid,
            "window": cls._window_ease,
        }
        iiter = range(indexes) if isinstance(indexes, int) else indexes
        ops = []
        for idx in iiter:
            prefix = f"{outer_prefix}{idx}_"
            opkwargs = {
                k.removeprefix(prefix): kwargs.pop(k)
                for k in tuple(kwargs)
                if k.startswith(prefix)
            }
            if not opkwargs:
                break
            optype = opkwargs.pop("type", None)
            if not isinstance(optype, str):
                errstr = f"Bad type or missing op type at index {idx}. {idx}_type resulted in {optype}"
                raise ValueError(errstr)  # noqa: TRY004
            handler = op_map.get(optype.strip().lower())
            if handler is None:
                errstr = f"Unknown operation type: {optype}"
                raise ValueError(errstr)
            opkwargs |= opkwargs.pop("kwargs", {})
            ops.append(partial(handler, **opkwargs))
        return partial(cls._evaluate_ops, ops=tuple(ops))

    @classmethod
    def get_ease_function(
        cls,
        *,
        mode: str | None = None,
        # When set implies using a step ease mode with the specified transition point.
        step_threshold: float | None = None,
        # When set implies using a margin ease mode. Setting both step_threshold and
        # this parameter is invalid.
        margin: float | None = None,
        # Only used when margin is set. Controls whether the margin is at end of the
        # bracket or middle.
        end_margin: bool = True,
        # Only used for poly smoothstep (smootherstep, smootheststep) modes.
        # Default powers are 2, 3, and 4 respectively.
        smoothstep_power: float | None = None,
        # Inverts the ease result.
        invert: bool = False,
        # Flips the shape of the ease curve.
        flip: bool = False,
        # Power to apply to the input before anything else like flipping/windowing.
        power_in_raw: float = 1.0,
        # Power applied to the input after transformations like windowing but before the
        # actual ease function.
        power_in: float = 1.0,
        distro_in: str | None = None,
        # Applied before power.
        distro_out: str | None = None,
        # Power applied to the output immediately after the ease function.
        power_out_raw: float = 1.0,
        # Power applied to the output before returning it (after inversion, etc).
        power_out: float = 1.0,
        # Controls input scaling, defining a window for the ease to work with.
        p_min: float = 0.0,
        p_max: float = 1.0,
        # Controls output scaling.
        scale_min: float = 0.0,
        scale_max: float = 1.0,
        # Only applies when scale_min/max is set clamp is enabled.
        # Adjusts the clamp range (0..1 by default) based on scale_min/max.
        scale_clamp: bool = True,
        clamp: bool = True,
        **kwargs: Any,
    ) -> EaseFunction:
        if mode is not None and step_threshold is None:
            mode = mode.strip().lower()
            fun = getattr(cls, f"ease_{mode}", None)
            if fun is None:
                errstr = f"Unknown ease mode {mode}"
                raise ValueError(errstr)
            if smoothstep_power is not None and mode in {
                "poly_smoothstep",
                "poly_smootherstep",
                "poly_smootheststep",
            }:
                fun = partial(fun, power=smoothstep_power)
        else:
            fun = None
        if step_threshold is not None:
            fun = partial(cls.ease_step_mid, threshold=step_threshold)
        elif margin is not None:
            fun = cls.make_margin_ease(
                margin=margin,
                end_margin=end_margin,
                fun=fun,
            )
        if fun is None:
            raise ValueError("No ease mode or implied mode specified")
        if distro_in is not None:
            di_kwargs = {
                k.removeprefix("distro_in_"): kwargs.pop(k)
                for k in tuple(kwargs.keys())
                if k.startswith("distro_in_")
            }
            fun = cls.make_distro_easer(
                mode=distro_in,
                fun=fun,
                apply_before=True,
                **di_kwargs,
            )
        if power_in != 1 or power_out_raw != 1:
            fun = partial(
                cls._pow_ease,
                fun=fun,
                input_power=power_in,
                output_power=power_out_raw,
            )
        if p_min != 0.0 or p_max != 1.0:
            fun = partial(cls._window_ease, fun=fun, p_min=p_min, p_max=p_max)
        if flip:
            fun = partial(cls._flip_ease, fun=fun)
            invert = not invert
        if invert:
            fun = partial(cls._invert_ease, fun=fun)
        if scale_min != 0 or scale_max != 1:
            spread = scale_max - scale_min
            fun = partial(cls._scale_ease, fun=fun, spread=spread, scale_min=scale_min)
        else:
            spread = None
        if clamp:
            cmin, cmax = (
                sorted((scale_min, scale_max))
                if scale_clamp and spread is not None
                else (0.0, 1.0)
            )
            fun = partial(cls._clamp_ease, fun=fun, min_val=cmin, max_val=cmax)
        if distro_out is not None:
            do_kwargs = {
                k.removeprefix("distro_out_"): kwargs.pop(k)
                for k in tuple(kwargs.keys())
                if k.startswith("distro_out_")
            }
            fun = cls.make_distro_easer(
                mode=distro_out,
                fun=fun,
                apply_after=True,
                **do_kwargs,
            )
        if power_in_raw != 1 or power_out != 1:
            fun = partial(
                cls._pow_ease,
                fun=fun,
                input_power=power_in_raw,
                output_power=power_out,
            )
        return fun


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

    # -------------------------------------------------------------------------
    # Geometric Twist / Commutator
    # -------------------------------------------------------------------------


#     def commutator(self, other: Self) -> Self:
#         """The Lie bracket / Clifford commutator: [A, B] = A*B - B*A = 2 * (A ^ B)."""
#         return (self * other) - (other * self)
#
#     def twist_direction(self) -> torch.Tensor:
#         """
#         Extracts the pure orthogonal vector direction of the rotation plane (blade_v).
#         This represents the direction 90 degrees away from the interpolation arc.
#         """
#         if self.blade_v is None:
#             raise ValueError("No rotation blade defined for twist extraction")
#         return self.blade_v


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
        split_sign: bool = False,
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
        self.split_sign = split_sign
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
                anchor_a = anchor_b * anchor_b_scale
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
            split_sign=self.split_sign,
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
        a_inv = ~a
        diff = a_inv * b
        diff_t = diff**t
        return self.tensor_out((a * diff_t).extract())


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

        # 1. MAGNITUDE GUIDANCE (Linear extrapolation of energy)
        # Norms are calculated per-pixel across channels
        norm_a = a.norm()
        norm_b = b.norm()
        guided_norm = (norm_b - norm_a).mul_(t).add_(norm_a).clamp_min_(self.eps)

        # 2. ROTATIONAL GUIDANCE (Hypercomplex Phase)
        # Relative rotation from a to b: Q = U^-1 * C
        diff = ~a * b

        # Extract angle & saturate with tanh
        current_angle = diff.angle()
        max_rad = (self.max_angle_deg / 180.0) * torch.pi
        target_angle = current_angle.mul(t)
        guided_angle = (target_angle / max_rad).tanh_().mul_(max_rad)

        # Reconstruct the rotated difference with the guided angle
        guided_diff = diff.with_angle(guided_angle)

        # 3. APPLY ROTATION AND SCALE TO GUIDED MAGNITUDE
        # Rotate a by our guided rotation
        rotated = a * guided_diff

        # Normalize the rotated result to unit length, then scale by our guided norm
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
            raise RuntimeError("Unhandled twist mode")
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
        return tuple(h / h.norm() for h in args)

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
        dot_u_b = (u_base * hb.vector_tensor).sum(dim=-1, keepdim=True)
        v_perp = hb.vector_tensor - dot_u_b * u_base
        v_perp_norm = torch.linalg.norm(
            v_perp,
            dim=-1,
            keepdim=True,
        ).clamp_min_(self.eps)
        v_base = v_perp / v_perp_norm

        # Build orthonormal basis (p, q) in the orthogonal complement space
        if self.twist_reference is not None:
            r1 = self.twist_reference.movedim(self.dim, -1)
        else:
            r1 = ha.vector_tensor.roll(1, -1)
        p = (
            r1
            - (r1 * u_base).sum(dim=-1, keepdim=True) * u_base
            - (r1 * v_base).sum(dim=-1, keepdim=True) * v_base
        )
        p = p.div_(torch.linalg.norm(p, dim=-1, keepdim=True).clamp_min_(self.eps))

        r2 = r1.roll(1, dims=-1)
        q = (
            r2
            - (r2 * u_base).sum(dim=-1, keepdim=True) * u_base
            - (r2 * v_base).sum(dim=-1, keepdim=True) * v_base
            - (r2 * p).sum(dim=-1, keepdim=True) * p
        )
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
        dot_u_b = (u_base * hb.vector_tensor).sum(dim=-1, keepdim=True)
        v_perp = hb.vector_tensor - dot_u_b * u_base
        v_base = v_perp / v_perp.norm(dim=-1, keepdim=True).clamp_min_(self.eps)

        if self.twist_reference is not None:
            c = self.twist_reference.movedim(self.dim, -1)
        else:
            c = ha.vector_tensor.roll(1, -1).add_(
                hb.vector_tensor.roll(-1, -1),
            )

        # Double Gram-Schmidt: strip components along a and b
        c_perp = (
            c
            - (c * u_base).sum(dim=-1, keepdim=True) * u_base
            - (c * v_base).sum(dim=-1, keepdim=True) * v_base
        )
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

        if self.twist_reference is not None:
            hc = ha.promote(self.twist_reference)
        else:
            hc = ha.promote(ha.vector_tensor.roll(1, -1), move_dim=False)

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

    def twist_boost(self, ha: Hypercomplex, hb: Hypercomplex) -> Hypercomplex:
        # Relativistic Boost: hyperbolic acceleration along geodesics
        diff = ~ha * hb
        t = self.t
        t_scalar = (
            t if not isinstance(t, torch.Tensor) else t.mean().detach().cpu().item()
        )
        boosted = ha * (diff**t_scalar)
        twist_vec = boosted.vector_tensor - ha.vector_tensor
        return ha.promote(twist_vec, move_dim=False)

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
        if self.twist_reference is not None:
            hc = ha.promote(self.twist_reference)
        else:
            hc = ha.promote(ha.vector_tensor.roll(1, -1), move_dim=False)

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

        if self.twist_reference is not None:
            hc = ha.promote(self.twist_reference)
        else:
            hc = ha.promote(ha.vector_tensor.roll(1, -1), move_dim=False)
        r2 = ~ha * hc  # plane span(a, c)

        # Lie bracket on Spin(D): R1 * R2 - R2 * R1
        # Uses _multiply_rrr twice!
        return (r1 * r2) - (r2 * r1)

    def twist_rotor_adjoint(self, ha: Hypercomplex, hb: Hypercomplex) -> Hypercomplex:
        # Primary geodesic rotor from a to b
        r1 = ~ha * hb

        # Secondary rotation against reference
        if self.twist_reference is not None:
            hc = ha.promote(self.twist_reference)
        else:
            hc = ha.promote(ha.vector_tensor.roll(1, -1), move_dim=False)
        r2 = ~ha * hc

        # Transport the plane of R2 along the geodesic R1: R1 * R2 * R1^-1
        r_transported = (r1 * r2) * ~r1

        # Apply the transported rotation to vector a
        v_adj = ha * r_transported
        return v_adj - ha

    def _twist_split_sign(
        self,
        ha: Hypercomplex,
        hb: Hypercomplex,
        *,
        op: Callable[[Self, Hypercomplex, Hypercomplex], Hypercomplex],
        split: bool | None = None,
        **kwargs: Any,
    ) -> Hypercomplex:
        if split is None or split == ha.split_sign:
            return op(self, ha, hb, **kwargs)
        orig_split_sign = ha.split_sign
        try:
            ha.split_sign = split
            hb.split_sign = split
            result = op(self, ha, hb, **kwargs)
            result.split_sign = orig_split_sign
            return result
        finally:
            ha.split_sign = orig_split_sign
            hb.split_sign = orig_split_sign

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
        op1=partial(_twist_split_sign, op=twist_reflection, split=True),
        op2=twist_nullspace,
        op3=twist_double_rotation,
    )

    twist_relativistic_thomas_precession = partialmethod(
        _twist_higher_order,
        op1=partial(_twist_split_sign, op=twist_curvature, split=True),
        op2=partial(_twist_split_sign, op=twist_nullspace, split=False),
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


# Hypercomplex CFG that extrapolates magnitude while smoothly saturating
# channel rotation (preventing the circle-wrap inversion bug).
def hyper_curl_blend(
    a: torch.Tensor,
    b: torch.Tensor,
    t: float | torch.Tensor,
    *,
    blend_mode: str | Callable = torch.lerp,
    hypercomplex_mode: str = "cayley_dickson",
    # One of: commutator, anti_commutator, rotator_sandwich_bab, rotator_sandwich_aba, associator
    twist_mode: str = "commutator",
    twist_blend_mode: str | Callable | None = None,
    twist_blend_scale: float | None = 2.0,
    twist_diff_scale: float | None = None,
    twist_scale: float = 0.5,
    twist_diff_base_a: bool = True,
    # Only used in associator mode.
    associator_reference: torch.Tensor | None = None,
    normalize_twist: bool = True,
    split_sign: bool = False,
    return_twist: bool = False,
    dim: int = 1,
    flip: bool = False,
    roll: int = 0,
    eps: float | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    hypercomplex_mode = hypercomplex_mode.strip().lower()
    if hypercomplex_mode == "cayley_dickson":
        hypercomplex_class = CayleyDicksonHypercomplex
    elif hypercomplex_mode == "clifford":
        hypercomplex_class = CliffordHypercomplex
    else:
        raise ValueError("Bad hypercomplex_mode")
    twist_mode = twist_mode.strip().lower()
    if twist_mode not in {
        "commutator",
        "anti_commutator",
        "rotator_sandwich_bab",
        "rotator_sandwich_aba",
        "associator",
    }:
        raise ValueError("Unknown twist mode")
    if twist_mode == "associator" and a.shape[dim] < 8:
        raise ValueError("Dimension too small for associator mode, must be 8+")
    bf = get_blend_function(blend_mode)
    tbf = get_blend_function(twist_blend_mode)
    kwargs = pass_kwargs(kwargs)
    eps = get_eps(eps=eps, ref=a)
    hc = partial(hypercomplex_class, target_dim=dim, eps=eps, split_sign=split_sign)
    if roll:
        a, b = a.roll(roll, dims=dim), b.roll(roll, dims=dim)
    if flip:
        a, b = a.flip(dim), b.flip(dim)
    linear_blend = bf(a, b, t, **kwargs)
    base = a if twist_diff_base_a else b
    if tbf is None:
        linear_diff = b - base if twist_diff_base_a else a - base
    else:
        twist_t = t if twist_blend_scale is None else twist_blend_scale
        linear_diff = tbf(a, b, twist_t, **kwargs) - base
    if twist_diff_scale not in (None, 1.0):
        linear_diff *= twist_diff_scale
    hyper_a = hc(tensor=b - linear_diff)
    hyper_b = hyper_a.promote(a + linear_diff)
    linear_diff = linear_diff.movedim(hyper_a.target_dim, -1)
    if twist_mode in {"commutator", "anti_commutator"}:
        fprod, bprod = hyper_a * hyper_b, hyper_b * hyper_a
        twist_base = fprod - bprod if twist_mode == "commutator" else fprod + bprod
    elif twist_mode in {"rotator_sandwich_bab", "rotator_sandwich_aba"}:
        twist_base = (
            (hyper_b * hyper_a * hyper_b**-1.0)
            if twist_mode == "rotator_sandwich_bab"
            else (hyper_a * hyper_b * hyper_a**-1.0)
        )
    elif twist_mode == "associator":
        hyper_c = (
            hyper_a.promote(associator_reference.to(a))
            if associator_reference is not None
            else (hyper_b - hyper_a if twist_diff_base_a else hyper_a - hyper_b)
        )
        twist_base = ((hyper_a * hyper_b) * hyper_c) - (hyper_a * (hyper_b * hyper_c))

    else:
        raise RuntimeError("Impossible unhandled twist mode")

    twist_vector = twist_base.to_vector(hyper_a)

    if normalize_twist:
        tbase_norm = twist_vector.norm()
        ld_norm_scaled = (
            hyper_a.promote(linear_diff, move_dim=False).norm().mul_(twist_scale)
        )
        normalized_twist = twist_vector / tbase_norm
        scaled_twist = (normalized_twist * ld_norm_scaled).extract()
    else:
        scaled_twist = twist_vector.extract()
        if twist_scale != 1:
            scaled_twist *= twist_scale
    result = scaled_twist if return_twist else linear_blend.add_(scaled_twist)
    if flip:
        result = result.flip(dims=dim)
    if roll:
        result = result.roll(roll * -1, dims=dim)
    return result


def clifford_geometric_blend(
    a: torch.Tensor,
    b: torch.Tensor,
    t: float | torch.Tensor,
    *,
    blend_mode: str | Callable = torch.lerp,
    # One of: "commutator", "double_rotation", "trivector_dual", "holonomy", "hyperbolic_boost"
    twist_mode: str = "commutator",
    twist_blend_mode: str | Callable | None = None,
    twist_blend_scale: float | None = 2.0,
    twist_diff_scale: float | None = None,
    twist_scale: float = 0.5,
    twist_diff_base_a: bool = True,
    # Optional 3rd reference vector for trivector_dual, holonomy, or double_rotation
    reference: torch.Tensor | None = None,
    # For double_rotation: ratio of rotation speed in plane 2 relative to plane 1
    # 1.0 = isoclinic (Clifford) rotation
    second_angle_scale: float = 1.0,
    normalize_twist: bool = True,
    split_sign: bool = False,
    return_twist: bool = False,
    dim: int = 1,
    eps: float | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    twist_mode = twist_mode.strip().lower()
    valid_modes = {
        "commutator",
        "bivector_curl",
        "double_rotation",
        "isoclinic",
        "trivector_dual",
        "nullspace_push",
        "holonomy",
        "curvature_loop",
        "hyperbolic_boost",
    }
    if twist_mode not in valid_modes:
        errstr = (
            f"Unknown twist_mode '{twist_mode}'. Expected one of: {sorted(valid_modes)}"
        )
        raise ValueError(errstr)

    d_size = a.shape[dim]
    if twist_mode in {"double_rotation", "isoclinic"} and d_size < 4:
        errstr = f"'{twist_mode}' requires target dimension >= 4 (got {d_size})"
        raise ValueError(errstr)
    if twist_mode in {"trivector_dual", "nullspace_push"} and d_size < 3:
        errstr = f"'{twist_mode}' requires target dimension >= 3 (got {d_size})"
        raise ValueError(errstr)

    bf = get_blend_function(blend_mode)
    tbf = get_blend_function(twist_blend_mode)
    kwargs = pass_kwargs(kwargs)
    eps = get_eps(eps=eps, ref=a)

    use_split = split_sign or (twist_mode == "hyperbolic_boost")
    hc = partial(CliffordHypercomplex, target_dim=dim, eps=eps, split_sign=use_split)

    linear_blend = bf(a, b, t, **kwargs)
    base = a if twist_diff_base_a else b

    if tbf is None:
        linear_diff = b - base if twist_diff_base_a else a - base
    else:
        twist_t = t if twist_blend_scale is None else twist_blend_scale
        linear_diff = tbf(a, b, twist_t, **kwargs) - base

    if twist_diff_scale not in (None, 1.0):
        linear_diff = linear_diff * twist_diff_scale

    hyper_a = hc(tensor=b - linear_diff)
    hyper_b = hyper_a.promote(a + linear_diff)
    linear_diff_internal = linear_diff.movedim(hyper_a.target_dim, -1)

    # -------------------------------------------------------------------------
    # Geometric Weirdness Engines
    # -------------------------------------------------------------------------

    if twist_mode in {"commutator", "bivector_curl"}:
        # Standard Bivector Lie Bracket: [a, b] = 2(a ^ b)
        # to_vector() projects along b_perp (direction of b orthogonal to a)
        fprod, bprod = hyper_a * hyper_b, hyper_b * hyper_a
        twist_rotor = fprod - bprod
        twist_vector = twist_rotor.to_vector(hyper_a)

    elif twist_mode in {"double_rotation", "isoclinic"}:
        # Double Rotation: Simultaneously rotates in Plane 1 = span(u, v)
        # AND in the completely orthogonal 2D complement plane Plane 2 = span(p, q)
        u_base = hyper_a.tensor / hyper_a.tensor.norm(
            dim=-1,
            keepdim=True,
        ).clamp_min_(eps)
        dot_u_b = (u_base * hyper_b.tensor).sum(dim=-1, keepdim=True)
        v_perp = hyper_b.tensor - dot_u_b * u_base
        v_base = v_perp / v_perp.norm(dim=-1, keepdim=True).clamp_min(eps)

        # Build orthonormal basis (p, q) in the orthogonal complement space
        if reference is not None:
            r1 = reference.movedim(dim, -1)
        else:
            r1 = hyper_a.tensor.roll(1, dims=-1)
        p = (
            r1
            - (r1 * u_base).sum(dim=-1, keepdim=True) * u_base
            - (r1 * v_base).sum(dim=-1, keepdim=True) * v_base
        )
        p = p / p.norm(dim=-1, keepdim=True).clamp_min_(eps)

        r2 = r1.roll(1, dims=-1)
        q = (
            r2
            - (r2 * u_base).sum(dim=-1, keepdim=True) * u_base
            - (r2 * v_base).sum(dim=-1, keepdim=True) * v_base
            - (r2 * p).sum(dim=-1, keepdim=True) * p
        )
        q = q / q.norm(dim=-1, keepdim=True).clamp_min_(eps)

        # Primary angle between a and b
        rel_rotor = ~hyper_a * hyper_b
        theta_1 = rel_rotor.angle()
        theta_2 = theta_1 * second_angle_scale

        # Energy to spin into the second plane
        b_perp_norm = v_perp.norm(dim=-1, keepdim=True)
        # Gyroscopic displacement in the orthogonal complement plane
        disp_p = b_perp_norm * (theta_2.cos() - 1.0) * p
        disp_q = b_perp_norm * theta_2.sin() * q
        twist_vec = disp_p + disp_q
        twist_vector = hyper_a.promote(twist_vec, move_dim=False)

    elif twist_mode in {"trivector_dual", "nullspace_push"}:
        # 3-Blade Nullspace Push: Finds the unique vector direction perpendicular
        # to BOTH a and b spanned by a 3rd reference vector c
        u_base = hyper_a.tensor / hyper_a.tensor.norm(
            dim=-1,
            keepdim=True,
        ).clamp_min_(eps)
        dot_u_b = (u_base * hyper_b.tensor).sum(dim=-1, keepdim=True)
        v_perp = hyper_b.tensor - dot_u_b * u_base
        v_base = v_perp / v_perp.norm(dim=-1, keepdim=True).clamp_min_(eps)

        if reference is not None:
            c = reference.movedim(dim, -1)
        else:
            c = hyper_a.tensor.roll(1, dims=-1).add_(hyper_b.tensor.roll(-1, dims=-1))

        # Double Gram-Schmidt: strip components along a and b
        c_perp = (
            c
            - (c * u_base).sum(dim=-1, keepdim=True) * u_base
            - (c * v_base).sum(dim=-1, keepdim=True) * v_base
        )
        c_norm = c_perp.norm(dim=-1, keepdim=True).clamp_min_(eps)
        w_dir = c_perp.div_(c_norm)

        # Scale by the area of the a ^ b bivector to couple with angular divergence
        rel_rotor = ~hyper_a * hyper_b
        sin_theta = rel_rotor.angle().sin_().abs_()
        twist_vec = w_dir * v_perp.norm(dim=-1, keepdim=True).mul_(sin_theta)
        twist_vector = hyper_a.promote(twist_vec, move_dim=False)

    elif twist_mode in {"holonomy", "curvature_loop"}:
        # Curvature Holonomy Loop: R_2^-1 * R_1^-1 * R_2 * R_1
        # Traces a closed loop across non-commuting rotation planes
        r1_rotor = ~hyper_a * hyper_b
        r1_rotor = r1_rotor.with_angle(r1_rotor.angle() * twist_scale)

        if reference is not None:
            hyper_c = hyper_a.promote(reference)
        else:
            hyper_c = hyper_a.promote(hyper_a.extract().roll(1, dims=dim))

        r2_rotor = ~hyper_a * hyper_c
        r2_rotor = r2_rotor.with_angle(r2_rotor.angle() * twist_scale)

        # Apply sequential path to vector a: R1 -> R2 -> R1^-1 -> R2^-1
        v_loop = hyper_a * r1_rotor
        v_loop = v_loop * r2_rotor
        v_loop = v_loop * ~r1_rotor
        v_loop = v_loop * ~r2_rotor

        # Curvature displacement
        twist_vec = v_loop.tensor - hyper_a.tensor
        twist_vector = hyper_a.promote(twist_vec, move_dim=False)

    elif twist_mode == "hyperbolic_boost":
        # Relativistic Boost: hyperbolic acceleration along geodesics
        diff = ~hyper_a * hyper_b
        t_scalar = (
            t if not isinstance(t, torch.Tensor) else t.mean().detach().cpu().item()
        )
        boosted = hyper_a * (diff**t_scalar)
        twist_vec = boosted.tensor - hyper_a.tensor
        twist_vector = hyper_a.promote(twist_vec, move_dim=False)

    # -------------------------------------------------------------------------
    # Scaling & Blending Output
    # -------------------------------------------------------------------------

    if normalize_twist:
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
        if twist_scale != 1.0:
            scaled_twist = scaled_twist * twist_scale

    return scaled_twist if return_twist else linear_blend.add_(scaled_twist)


BLEND_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}


class BlendMode:
    __slots__ = (
        "allow_scale",
        "blend_dtype",
        "blend_flatten_start_dim",
        "blend_permute",
        "f",
        "f_kwargs",
        "f_raw",
        "force_rescale",
        "fork_rng",
        "invert_scale",
        "norm",
        "norm_dims",
        "permute_inverse",
        "rescale_dims",
        "rescale_max",
        "rescale_min",
        "rev",
        "scale_multiplier",
        "scale_offset",
        "visible",
    )

    class _Empty:
        pass

    def __init__(
        self,
        f: Callable,
        *,
        norm: bool | Callable | str | None = None,
        norm_dims: tuple = (-3, -2, -1),
        rev: bool = False,
        allow_scale: bool = True,
        rescale_dims: tuple = (-3, -2, -1),
        rescale_min: float = 0.0,
        rescale_max: float = 1.0,
        force_rescale: bool = False,
        fork_rng: bool = False,
        invert_scale: float | None = None,
        scale_multiplier: float = 1.0,
        scale_offset: float = 0.0,
        blend_dtype: str | torch.dtype | None = None,
        blend_permute: Sequence[int] | None = None,
        blend_flatten_start_dim: int | None = None,
        visible: bool = True,
        **kwargs: Any,
    ):
        self.f_raw = f
        self.f = f if not kwargs else partial(f, **kwargs)
        self.f_kwargs = kwargs
        if norm in {True, "range"}:
            norm = normalize
        elif norm in {"stdmean", "meanstd"}:
            norm = normalize_std_mean
        elif norm == "std":
            norm = partial(normalize_std_mean, center_strength=0)
        elif norm == "mean":
            norm = partial(normalize_std_mean, std_strength=0)
        elif norm is False:
            norm = None
        self.norm = norm
        self.norm_dims = norm_dims
        self.rev = rev
        self.allow_scale = allow_scale
        self.rescale_dims = rescale_dims
        self.rescale_min = rescale_min
        self.rescale_max = rescale_max
        self.force_rescale = force_rescale
        self.fork_rng = fork_rng
        self.invert_scale = invert_scale
        self.scale_offset = scale_offset
        self.scale_multiplier = scale_multiplier
        self.blend_flatten_start_dim = blend_flatten_start_dim
        if blend_permute is not None:
            self.blend_permute = tuple(blend_permute)
            inv_perms = torch.nn.utils.rnn.invert_permutation(
                torch.tensor(self.blend_permute, device="cpu"),
            )
            if inv_perms is None:
                errstr = (
                    f"Calculating inverse permutation for {self.blend_permute} failed!"
                )
                raise RuntimeError(errstr)
            self.permute_inverse = tuple(inv_perms.tolist())
        else:
            self.blend_permute = self.permute_inverse = None
        if isinstance(blend_dtype, str):
            blend_dtype = BLEND_DTYPES.get(blend_dtype, self._Empty)
            if blend_dtype is self._Empty:
                raise ValueError("Bad blend_dtype")
        self.blend_dtype = blend_dtype
        self.visible = visible

    def edited(self, *, f=_Empty, preserve_kwargs=True, **kwargs: Any) -> BlendMode:
        empty = self._Empty
        kwargs = (self.f_kwargs | kwargs) if preserve_kwargs else kwargs
        kwargs |= {
            k: v if (v := kwargs.get(k, empty)) is not empty else getattr(self, k)
            for k in (
                "norm",
                "norm_dims",
                "rev",
                "allow_scale",
                "rescale_dims",
                "rescale_min",
                "rescale_max",
                "force_rescale",
                "fork_rng",
                "invert_scale",
                "scale_multiplier",
                "scale_offset",
                "blend_dtype",
                "visible",
                "blend_flatten_start_dim",
                "blend_permute",
            )
        }
        return self.__class__(f if f is not empty else self.f_raw, **kwargs)

    def rescale(self, t, *, rescale_dims=_Empty):
        if t.ndim > 2:
            rescale_dims = (
                self.rescale_dims if rescale_dims is self._Empty else rescale_dims
            )
        else:
            # Meh.
            rescale_dims = -1
        tmin = torch.amin(t, keepdim=True, dim=rescale_dims)
        tmax = torch.amax(t, keepdim=True, dim=rescale_dims)
        return (
            (t - tmin).div_(tmax - tmin).clamp_(self.rescale_min, self.rescale_max),
            tmin,
            tmax,
        )

    def _blend_internal(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        t: torch.Tensor,
        *,
        norm_dims=_Empty,
        rescale_min_blend: float = 0.5,
        rescale_max_blend: float = 0.5,
        rescale_min_blend_function: Callable = torch.lerp,
        rescale_max_blend_function: Callable = torch.lerp,
        **kwargs: Any,
    ) -> torch.Tensor:
        if self.force_rescale:
            a, amin, amax = self.rescale(a)
            b, bmin, bmax = self.rescale(b)
        with torch.random.fork_rng(devices=(a.device, b.device), enabled=self.fork_rng):
            result = self.__call__internal(a, b, t, norm_dims=norm_dims, **kwargs)
        if not self.force_rescale:
            return result
        rmin = rescale_min_blend_function(amin, bmin, rescale_min_blend)
        rmax = rescale_max_blend_function(amax, bmax, rescale_max_blend)
        return result.mul_(rmax.sub_(rmin)).add_(rmin)

    _AT = TypeVar("_AT", torch.Tensor, float)

    def __call__(
        self,
        a: _AT,
        b: torch.Tensor | float,
        t: torch.Tensor | float,
        *,
        norm_dims=_Empty,
        **kwargs: Any,
    ) -> _AT:
        float_a = not isinstance(a, torch.Tensor)
        fsd = self.blend_flatten_start_dim
        if (fsd is not None or self.blend_permute is not None) and (
            float_a or a.ndim < 2
        ):
            raise ValueError(
                "Specifying permutations or flattening for input with less than two dimensions doesn't make sense",
            )
        blend_dtype = self.blend_dtype
        if float_a:
            a = torch.tensor(a, dtype=blend_dtype or torch.float64, device="cpu")
        else:
            orig_dtype = a.dtype
            if blend_dtype:
                a = a.to(dtype=blend_dtype)
        if not isinstance(b, torch.Tensor):
            b = a.new_tensor(b)
        elif blend_dtype:
            b = b.to(dtype=blend_dtype)
        if b.ndim > 1:
            b = b.broadcast_to(a.shape)
        if not isinstance(t, torch.Tensor):
            t = a.new_tensor(t)
        elif blend_dtype:
            t = t.to(dtype=blend_dtype)
        if t.ndim > 1:
            t = t.broadcast_to(a.shape)
        if float_a and (b.numel() != 1 or t.numel() != 1):
            raise ValueError(
                "When passing the 'a' parameter as a float, 'b' and 't' must either be float or 1-element tensors.",
            )

        if self.blend_permute is not None:
            n_perms = len(self.blend_permute)
            a, b, t = (
                tv.permute(self.blend_permute) if tv.ndim == n_perms else tv
                for tv in (a, b, t)
            )
            inv_perm = self.permute_inverse
        else:
            inv_perm = None
        if fsd is not None:
            if fsd < 0:
                fsd = a.ndim + fsd
            orig_shape = a.shape
            a, b, t = (tv.flatten(fsd) if fsd < tv.ndim else tv for tv in (a, b, t))
        else:
            orig_shape = None
        result = self._blend_internal(a, b, t, norm_dims=norm_dims, **kwargs)
        if orig_shape is not None:
            result = result.reshape(orig_shape)
        if inv_perm is not None:
            result = result.permute(inv_perm)
        if float_a:
            return result.mean().detach().cpu().item()
        return result.to(dtype=orig_dtype)

    def __call__internal(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        t: torch.Tensor | float,
        *,
        norm_dims=_Empty,
        **kwargs: Any,
    ) -> torch.Tensor:
        if self.rev:
            a, b = b, a
        if self.invert_scale is not None:
            t = self.invert_scale - t
        if self.scale_offset:
            t = t + self.scale_offset
        if self.scale_multiplier != 1.0:
            t = t * self.scale_multiplier
        result = self.f(a, b, t, **kwargs)
        if self.norm is None:
            return result
        return self.norm(
            result,
            reference_latent=torch.lerp(a, b, t),
            dim=self.norm_dims if norm_dims is self._Empty else norm_dims,
        )


class BlendingModes:
    BLEH = True

    def __init__(self, builtins=None):
        self.builtins = {} if builtins is None else builtins
        self.cache = {}

    def get_dict_key(self, k: dict):
        ds = frozenset(k.items())
        cached = self.cache.get(ds)
        if cached is not None:
            return cached
        name = k.get("name")
        if name is None:
            raise ValueError(
                "When passing a blend mode key as dict, a string 'name' key must exist.",
            )
        name = name.strip()
        base_bm = self.builtins.get(name)
        if base_bm is None:
            errstr = f"Unknown mode {name} for extended blend specification"
            raise ValueError(errstr)
        bm_kwargs = k.copy()
        del bm_kwargs["name"]
        bm = base_bm.edited(**bm_kwargs)
        self.cache[k] = bm
        return bm

    def get(self, k: str | dict, default=None):
        if isinstance(k, dict):
            return self.get_dict_key(k)
        result = self.builtins.get(k)
        if result is not None:
            return result
        result = self.cache.get(k)
        if result is not None:
            return result
        return self.try_extended(k, default=default)

    _simple_value_map: ClassVar = {
        "true": True,
        "false": False,
        "()": (),
        "none": None,
    }

    def parse_value(self, k: str, v: str):
        k = k.strip().lower()
        v = v.strip()
        if not v:
            raise ValueError("Empty value")
        if len(v) > 1 and v[0] == "^":
            literal_mode = True
            v = v[1:]
        else:
            literal_mode = False
        vl = v.lower()
        result = self._simple_value_map.get(vl, vl)
        if result is not vl:
            return result
        v0 = v[0]
        if v0.isdigit() or v0 in "-+":
            if "," in v:
                result = tuple(
                    self.parse_value(k, subv)
                    for subv in (_subv for _subv in v.split(",") if _subv.strip())
                )
                if len(result) > 1 and not all(
                    subv.__class__ is result[0].__class__ for subv in result[1:]
                ):
                    errstr = f"Mismatched items in list for key {k}"
                    raise ValueError(errstr)
                return result
            return float(v) if "." in v else int(v)
        if not literal_mode and k.startswith("blend"):
            # It won't be a numeric value here.
            result = self.builtins.get(v)
            if result is None:
                errstr = f"Unknown blend mode {v}"
                raise ValueError(errstr)
            return result
        return v

    def parse_arg(self, s: str, idx: int) -> tuple:
        kv = s.split("=", 1)
        if len(kv) != 2:
            errstr = f"Failed to parse argument at position {idx}"
            raise ValueError(errstr)
        k, v = kv[0].strip(), kv[1].strip()
        if not k:
            errstr = f"Empty key at argument position {idx}"
            raise ValueError(errstr)
        try:
            v_out = self.parse_value(k, v)
        except ValueError as exc:
            errstr = f"Parse failed at argument position {idx}: {exc}"
            raise ValueError(errstr) from exc
        return (k, v_out)

    def try_extended(self, k: str, default=None) -> object:
        if ":" not in k:
            return default
        name, *arglist = k.strip().split(":")
        name = name.strip()
        base_bm = self.builtins.get(name)
        if base_bm is None:
            errstr = f"Unknown mode {name} for extended blend specification"
            raise ValueError(errstr)
        bm_kwargs = dict(self.parse_arg(arg, idx) for idx, arg in enumerate(arglist))
        bm = base_bm.edited(**bm_kwargs)
        self.cache[k] = bm
        return bm

    def items(self):
        return ((k, v) for k, v in self.builtins.items() if v.visible)

    def values(self):
        return (v for v in self.builtins.values() if v.visible)

    def __contains__(self, k: str) -> bool:
        return self.get(k) is not None

    def __iter__(self):
        return (k for k, _v in self.items())

    keys = __iter__

    def __setitem__(self, k: str, v) -> None:
        self.builtins[k] = v if isinstance(v, BlendMode) else BlendMode(v)

    def __getitem__(self, k: str) -> BlendMode:
        result = self.get(k)
        if result is None:
            raise KeyError(k)
        return result

    def __ior__(self, other: dict | object):
        if isinstance(other, dict):
            self.builtins |= {
                k: v if isinstance(v, BlendMode) else BlendMode(v)
                for k, v in other.items()
            }
            return self
        self.builtins |= other.builtins
        self.cache |= other.cache
        return self

    def __or__(self, other: dict | object) -> object:
        clone = self.__class__()
        clone.builtins = self.builtins.copy()
        clone.cache = self.cache.copy()
        if isinstance(other, dict):
            clone.builtins |= {
                k: v if isinstance(v, BlendMode) else BlendMode(v)
                for k, v in other.items()
            }
            return clone
        clone.builtins |= other.builtins
        clone.cache |= other.cache
        return clone

    def copy(self):
        return self | {}


BLENDING_MODES = {
    # Args:
    #   - a (tensor): Latent input 1
    #   - b (tensor): Latent input 2
    #   - t (float): Blending factor
    "lerp": BlendMode(torch.lerp),
    "a_only": BlendMode(lambda a, _b, t: a * t, allow_scale=False),
    "b_only": BlendMode(lambda _a, b, t: b * t, allow_scale=False),
    # Interpolates between tensors a and b using normalized linear interpolation.
    # This definitely isn't biSLERP.
    "bislerp_wrong": BlendMode(torch.lerp, norm=normalize),
    # "^"bislerp": BlendMode(lambda a, b, t: (1 - t) * a + t * b, normalize),
    "slerp": BlendMode(altslerp),
    "slerp_comfy": BlendMode(altslerp, alt_mode=1),
    # Transfer the color from `b` to `a` by t` factor
    "colorize": BlendMode(torch.lerp),
    # Interpolates between tensors a and b using cosine interpolation.
    "cosinterp": BlendMode(
        lambda a, b, t: ((a + b).sub_((a - b).mul_((t * torch.pi).cos()))).div_(2),
    ),
    # Interpolates between tensors a and b using cubic interpolation.
    "cuberp": BlendMode(
        lambda a, b, t: (b - a).mul_((3 * t**2).sub_(2 * t**3)).add_(a),
    ),
    # Interpolates between tensors a and b using normalized linear interpolation,
    # with a twist when t is greater than or equal to 0.5.
    "hslerp": BlendMode(hslerp),
    "hslerpalt": BlendMode(hslerp_alt2),
    "hslerpalt110x": BlendMode(hslerp_alt2, sign_order=(1.1, -1.1)),
    "hslerpalt125x": BlendMode(hslerp_alt2, sign_order=(1.25, -1.25)),
    "hslerpalt150x": BlendMode(hslerp_alt2, sign_order=(1.5, -1.5)),
    "hslerpalt300x": BlendMode(hslerp_alt2, sign_order=(3.0, -3.0)),
    "hslerpaltflipsign": BlendMode(hslerp_alt2, sign_order=(-1.0, 1.0)),
    "hslerpaltflipsign110x": BlendMode(hslerp_alt2, sign_order=(-1.1, 1.1)),
    "hslerpaltflipsign125x": BlendMode(hslerp_alt2, sign_order=(-1.25, 1.25)),
    "hslerpaltflipsign150x": BlendMode(hslerp_alt2, sign_order=(-1.5, 1.5)),
    "hslerpaltflipsign300x": BlendMode(hslerp_alt2, sign_order=(-3.0, 3.0)),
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
    "gradient": BlendMode(gradient_blend),
    # Adds tensor b to tensor a, scaled by t.
    "inject": BlendMode(lambda a, b, t: (b * t).add_(a)),
    "injecthalf": BlendMode(lambda a, b, t: (b * (t * 0.5)).add_(a)),
    "injectquarter": BlendMode(lambda a, b, t: (b * (t * 0.25)).add_(a)),
    "inject_difference": BlendMode(lambda a, b, t: (a - b).mul_(t).add_(a)),
    "inject_copysign_a": BlendMode(lambda a, b, t: (b * t).add_(a).copysign_(a)),
    "inject_copysign_b": BlendMode(lambda a, b, t: (b * t).add_(a).copysign_(b)),
    "inject_avoidsign_a": BlendMode(lambda a, b, t: (b * t).add_(a).copysign_(a.neg())),
    "inject_avoidsign_b": BlendMode(lambda a, b, t: (b * t).add_(a).copysign_(b.neg())),
    "cfg": BlendMode(torch.lerp),
    "cfg_base_a": BlendMode(lambda a, b, t: (a - b).mul_(t).add_(a)),
    # Interpolates between tensors a and b using linear interpolation.
    "lerp050x": BlendMode(lambda a, b, t: a.lerp(b, t).mul_(0.5)),
    "lerp075x": BlendMode(lambda a, b, t: a.lerp(b, t).mul_(0.75)),
    "lerp110x": BlendMode(lambda a, b, t: a.lerp(b, t).mul_(1.1)),
    "lerp125x": BlendMode(lambda a, b, t: a.lerp(b, t).mul_(1.25)),
    "lerp150x": BlendMode(lambda a, b, t: a.lerp(b, t).mul_(1.5)),
    "lerp_copysign_a": BlendMode(
        lambda a, b, t: a.lerp(b, t).copysign_(a),
    ),
    "lerp_copysign_b": BlendMode(
        lambda a, b, t: a.lerp(b, t).copysign_(b),
    ),
    "lerp_avoidsign_a": BlendMode(
        lambda a, b, t: a.lerp(b, t).copysign_(a.neg()),
    ),
    "lerp_avoidsign_b": BlendMode(
        lambda a, b, t: a.lerp(b, t).copysign_(b.neg()),
    ),
    "weighted_average": BlendMode(
        lambda a, b, t: (b * t).add_(a) / (1.0 + abs(t)),
    ),
    # Simulates a brightening effect by adding tensor b to tensor a, scaled by t.
    "lineardodge": BlendMode(lambda a, b, t: (b * t).add_(a)),
    "copysign": BlendMode(lambda a, b, _t: torch.copysign(a, b)),
    "probcopysign": BlendMode(
        lambda a, b, t: prob_blend(a, b, t).copysign_(a),
    ),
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
    # Simulates a brightening effect by dividing a by (1 - b) with a small epsilon to avoid division by zero.
    "colordodge": BlendMode(
        lambda a, b, _t: a / (1 - b + 1e-6),
        allow_scale=False,
        force_rescale=True,
    ),
    "difference": BlendMode(
        lambda a, b, t: abs(a - b) * t,
        # normalize,
        allow_scale=False,
        force_rescale=True,
    ),
    "exclusion": BlendMode(
        lambda a, b, t: (a + b - 2 * a * b) * t,
        # normalize,
        allow_scale=False,
        force_rescale=True,
    ),
    "glow": BlendMode(
        lambda a, b, _t: torch.where(
            a <= 1,
            a**2 / (1 - b + 1e-6),
            b * (a - 1) / (a + 1e-6),
        ),
        allow_scale=False,
        force_rescale=True,
    ),
    "hardlight": BlendMode(
        lambda a, b, t: (
            (
                2 * a * b * (a < 0.5).float()
                + (1 - 2 * (1 - a) * (1 - b)) * (a >= 0.5).float()
            )
            * t
        ),
        allow_scale=False,
        force_rescale=True,
    ),
    "linearlight": BlendMode(
        lambda a, b, _t: torch.where(b <= 0.5, a + 2 * b - 1, a + 2 * (b - 0.5)),
        force_rescale=True,
    ),
    "multiply": BlendMode(
        lambda a, b, t: (a * t).mul_(b * t),
        norm=normalize,
        allow_scale=False,
    ),
    "multiply_by_b": BlendMode(
        lambda a, b, _t: a * b,
        allow_scale=False,
    ),
    "overlay": BlendMode(
        lambda a, b, t: (
            (2 * a * b + a**2 - 2 * a * b * a) * t
            if torch.all(b < 0.5)
            else (1 - 2 * (1 - a) * (1 - b)) * t
        ),
        allow_scale=False,
        force_rescale=True,
    ),
    # Combines tensors a and b using the Pin Light formula.
    "pinlight": BlendMode(
        lambda a, b, _t: torch.where(
            b <= 0.5,
            torch.min(a, 2 * b),
            torch.max(a, 2 * b - 1),
        ),
        force_rescale=True,
    ),
    "reflect": BlendMode(
        lambda a, b, _t: torch.where(
            b <= 1,
            b**2 / (1 - a + 1e-6),
            a * (b - 1) / (b + 1e-6),
        ),
        allow_scale=False,
        force_rescale=True,
    ),
    "screen": BlendMode(
        lambda a, b, t: 1 - (1 - a) * (1 - b) * (1 - t),
        allow_scale=False,
        force_rescale=True,
    ),
    "subtract": BlendMode(lambda a, b, t: a * t - b * t, allow_scale=False),
    "subtract_b": BlendMode(lambda a, b, t: a - b * t, allow_scale=False),
    "subtract_b_scaleup_a": BlendMode(
        lambda a, b, t: a * (1.0 + t) - b * t,
        allow_scale=False,
    ),
    "vividlight": BlendMode(
        lambda a, b, _t: torch.where(
            b <= 0.5,
            a / (1 - 2 * b + 1e-6),
            (a + 2 * b - 1) / (2 * (1 - b) + 1e-6),
        ),
        allow_scale=False,
        force_rescale=True,
    ),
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
    "tiered_blend": BlendMode(
        tiered_blend,
        visible=False,
    ),
    "sp_circular_interpolation": BlendMode(sp_circular_interpolation),
    "geodesic_square_matrix": BlendMode(geodesic_square_matrix),
    "fft_blend": BlendMode(fft_blend),
    "fft_phase_blend": BlendMode(partial(fft_blend, magnitude_blend_multiplier=0.0)),
    "fft_magnitude_blend": BlendMode(partial(fft_blend, phase_blend_multiplier=0.0)),
    "decomp_rank_blend": BlendMode(DecompBlend.rank_slice_blend),
    "decomp_diff": BlendMode(DecompBlend.rank_blend),
    "chain": BlendMode(chain_blend, visible=False),
    "pct_limited_025": BlendMode(partial(pct_limit_blend, diff_limit=0.25)),
    "moment_aligned": BlendMode(moment_aligned_blend),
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
    "magnitude_direction_blend": BlendMode(magnitude_direction_blend),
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
    "hyper_slerp": BlendMode(hyper_slerp),
    "hyper_polar_slerp": BlendMode(hyper_polar_slerp),
    "hyper_curl_blend": BlendMode(hyper_curl_blend),
    "clifford_geometric_blend": BlendMode(clifford_geometric_blend),
    "hyper_geometric_blend": BlendMode(hyper_geometric_blend),
    "hyper_geometric_blend_cd": BlendMode(
        hyper_geometric_blend,
        hypercomplex_mode="cayley_dickson",
    ),
}

BLENDING_MODES |= {
    f"norm{k}": v.edited(norm=normalize)
    for k, v in BLENDING_MODES.items()
    if k != "hslerp" and v.norm is None
}

BLENDING_MODES |= {f"rev{k}": v.edited(rev=True) for k, v in BLENDING_MODES.items()}

BLENDING_MODES = BlendingModes(BLENDING_MODES)

BIDERP_MODES = {
    k: v.edited(norm_dims=0)
    for k, v in BLENDING_MODES.items()
    if (v.allow_scale or OVERRIDE_NO_SCALE) and not k.endswith("slerp")
}

BIDERP_MODES |= {
    "hslerp": hslerp_alt,
    "bislerp": slerp_orig,
    "altbislerp": altslerp,
    "revaltbislerp": lambda a, b, t: altslerp(b, a, t),
    "bibislerp": BLENDING_MODES["bislerp_wrong"].edited(norm_dims=0),
    "revhslerp": lambda a, b, t: hslerp_alt(b, a, t),
    "revbislerp": lambda a, b, t: slerp_orig(b, a, t),
    "revbibislerp": BLENDING_MODES["revbislerp_wrong"].edited(norm_dims=0),
}

FILTER_PRESETS = {
    "none": (),
    "bandpass": (
        (5, 0.0),  # Low-pass filter
        (15, 1.0),  # Pass-through filter (allows mid-range frequencies)
        (25, 0.0),  # High-pass filter
    ),
    "lowpass": (
        (
            10,
            1.0,
        ),
    ),  # Allows low-frequency components, suppresses high-frequency components
    "highpass": (
        (
            10,
            0.0,
        ),
    ),  # Suppresses low-frequency components, allows high-frequency components
    "passthrough": ((10, 1.0),),  # Passes all frequencies unchanged, no filtering
    "gaussianblur": (
        (
            10,
            0.5,
        ),  # Blurs the image by allowing a range of frequencies with a Gaussian shape
    ),
    "edge": (
        (
            10,
            2.0,
        ),
    ),  # Enhances edges and high-frequency features while suppressing low-frequency details
    "sharpen": (
        (
            10,
            1.5,
        ),
    ),  # Increases the sharpness of the image by emphasizing high-frequency components
    "multilowpass": ((5, 1.0), (10, 0.5), (15, 0.2)),  # Multi-scale low-pass filter
    "multihighpass": ((5, 0.0), (10, 0.5), (15, 0.8)),  # Multi-scale high-pass filter
    "multipassthrough": (
        (5, 1.0),
        (10, 1.0),
        (15, 1.0),
    ),  # Pass-through at different scales
    "multigaussianblur": ((5, 0.5), (10, 0.8), (15, 0.2)),  # Multi-scale Gaussian blur
    "multiedge": ((5, 1.2), (10, 1.5), (15, 2.0)),  # Multi-scale edge enhancement
    "multisharpen": ((5, 1.5), (10, 2.0), (15, 2.5)),  # Multi-scale sharpening
}


ENHANCE_METHODS = (
    "lowpass",
    "multilowpass",
    "highpass",
    "multihighpass",
    "bandpass",
    "randhilowpass",
    "randmultihilowpass",
    "randhibandpass",
    "randlowbandpass",
    "gaussianblur",
    "multigaussianblur",
    "edge",
    "multiedge",
    "sharpen",
    "multisharpen",
    "korniabilateralblur",
    "korniagaussianblur",
    "korniasharpen",
    "korniaedge",
    "korniarevedge",
    "korniarandblursharp",
    "renoise1",
    "renoise2",
)

UPSCALE_METHODS = (
    "bicubic",
    "nearest-exact",
    "bilinear",
    "area",
    "adaptive_avg_pool2d",
    "adaptive_max_pool2d",
    "fractional_max_pool2d",
    "lp_pool2d_1",
    "lp_pool2d_2",
    "lp_pool2d_4",
    *BIDERP_MODES.keys(),
    *(
        f"{meth}+{enh}"
        for meth in ("bicubic", "bislerp", "hslerp", "random")
        for enh in ENHANCE_METHODS
    ),
    "random",
    "randomaa",
)


RAND_UPSCALE_METHODS = (
    "bicubic",
    "colorize",
    "bislerp",
    "revcosinterp",
    "bilinear",
)

FILTER_SIZES = (
    np.array([1.0]),
    np.array([1.0, 1.0]),
    np.array([1.0, 2.0, 1.0]),
    np.array([1.0, 3.0, 3.0, 1.0]),
    np.array([1.0, 4.0, 6.0, 4.0, 1.0]),
    np.array([1.0, 5.0, 10.0, 10.0, 5.0, 1.0]),
    np.array([1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0]),
)


def make_filter(channels, dtype, size=3):
    a = FILTER_SIZES[size - 1]
    filt = torch.tensor(a[:, None] * a[None, :], dtype=dtype)
    filt /= torch.sum(filt)
    return filt[None, None, :, :].repeat((channels, 1, 1, 1))


def antialias_tensor(x, antialias_size):
    channels = x.shape[1]
    filt = make_filter(channels, x.dtype, antialias_size).to(x.device)
    return nnf.conv2d(x, filt, groups=channels, padding="same")


def enhance_tensor(  # noqa: PLR0911
    x,
    name,
    scale=1.0,
    sigma=None,
    *,
    skip_multiplier=1,
    adjust_scale=True,
):
    randitems = None
    orig_scale = scale
    randskip = 0
    if name == "randmultihilowpass":
        scale *= 0.1
        randskip = 4
        randitems = ("multilowpass", "multihighpass")
    elif name == "randhilowpass":
        scale *= 0.1
        randskip = 6
        randitems = ("lowpass", "highpass")
    elif name == "randlowbandpass":
        scale *= 0.25
        randskip = 1
        randitems = ("lowpass", "multilowpass", "bandpass")
    elif name == "randhibandpass":
        scale *= 0.25
        randskip = 1
        randitems = ("highpass", "multihighpass", "bandpass")
    elif name == "bandpass":
        scale *= 0.2
    elif name in {"renoise1", "renoise2"}:
        if sigma is None:
            return x
        noise_scale = (
            min(sigma / 6.0, 2.0 / max(sigma, 1e-05))
            if name == "renoise1"
            else sigma / 8.0
        )
        if noise_scale < 1e-04:
            return x
        noise = torch.randn_like(x)
        return noise.mul_(noise_scale).add_(x)
    if not adjust_scale:
        scale = orig_scale
    randskip = int(randskip * skip_multiplier)
    if randitems:
        ridx = torch.randint(len(randitems) + randskip, (1,), device="cpu").item()
        if ridx >= len(randitems):
            return x
        return enhance_tensor(x, randitems[ridx], scale=scale)
    fpreset = FILTER_PRESETS.get(name)
    if fpreset is not None:
        if not adjust_scale:
            scale *= 2
        return ffilter(x, 1, 1.0, fpreset, 0.5 * scale)
    if name == "korniabilateralblur":
        return x + (kf.bilateral_blur(x, (3, 3), 0.1, (1.5, 1.5)) - x) * (scale * 2.0)
    if name == "korniagaussianblur":
        return kf.gaussian_blur2d(x, (3, 3), (1.5, 1.5)) * scale
    if name == "korniasharpen":
        return x + (kf.unsharp_mask(x, (3, 3), (1.5, 1.5)) - x) * (scale / 2.0)
    if name in {"korniaedge", "korniarevedge"}:
        blur = kf.bilateral_blur(x, (3, 3), 0.1, (1.5, 1.5)) - x
        sharpened = kf.unsharp_mask(x, (3, 3), (1.5, 1.5)) - x
        if name == "korniarevedge":
            scale *= -1.0
        return x + (sharpened + blur) * (scale / 2.0)
    if name == "korniarandblursharp":
        return enhance_tensor(
            x,
            "korniagaussianblur"
            if torch.rand(1, device="cpu").item() < 0.5
            else "korniasharpen",
            scale=scale,
        )
    raise ValueError("Unknown enhancement")


@torch.no_grad()
def scale_samples(
    samples,
    width,
    height,
    *,
    mode="bicubic",
    mode_h=None,
    antialias_size=0,
    post_effect_strength=1.0,
    sigma=None,
):
    if mode_h is None:
        mode_h = mode
    mode, *enhancement = mode.split("+", 1)
    mode_h = mode_h.split("+", 1)[0]
    modes = (mode, mode_h)
    if "randomaa" in modes:
        raasize, useraa = torch.rand(2, device="cpu").detach()
        antialias_size = (int(raasize * 7) + 1) * int(useraa * 2)
    if "random" in modes or "randomaa" in modes:
        ridxs = torch.randint(
            len(RAND_UPSCALE_METHODS),
            (2,),
            dtype=torch.uint8,
        ).tolist()
        mode, mode_h = (
            m if mode not in {"random", "randomaa"} else RAND_UPSCALE_METHODS[ridx]
            for ridx, m in zip(ridxs, (mode, mode_h), strict=True)
        )
        mode_h = mode
    if mode in {"bicubic", "nearest-exact", "bilinear", "area"}:
        result = nnf.interpolate(
            samples,
            size=(height, width),
            mode=mode,
            antialias=antialias_size > 7,
        )
    elif mode == "adaptive_avg_pool2d":
        result = nnf.adaptive_avg_pool2d(samples, (height, width))
    elif mode == "adaptive_max_pool2d":
        result = nnf.adaptive_max_pool2d(samples, (height, width))
    elif mode == "fractional_max_pool2d":
        h, w = samples.shape[-2:]
        result = nnf.fractional_max_pool2d(
            samples,
            kernel_size=3,
            output_ratio=(height / h, width / w),
        )
    elif mode.startswith("lp_pool2d_"):
        h, w = samples.shape[-2:]
        result = nnf.lp_pool2d(
            samples,
            float(mode.rsplit("_", 1)[1]),
            kernel_size=(int(h // height), int(w // width)),
            ceil_mode=True,
        )
    else:
        result = biderp(samples, width, height, mode, mode_h)
    if enhancement:
        result = enhance_tensor(
            result,
            enhancement[-1],
            scale=post_effect_strength,
            sigma=sigma,
        )
    if antialias_size < 1 or antialias_size > 7:
        return result
    return antialias_tensor(result, antialias_size)


# Modified from ComfyUI
def biderp(samples, width, height, mode="bislerp", mode_h=None):
    if mode_h is None:
        mode_h = mode

    derp_w = (BIDERP_MODES if ":" not in mode else BLENDING_MODES).get(mode, slerp_orig)
    derp_h = (BIDERP_MODES if ":" not in mode_h else BLENDING_MODES).get(
        mode_h,
        slerp_orig,
    )

    def generate_bilinear_data(length_old, length_new, device):
        coords_1 = torch.arange(length_old, dtype=torch.float32, device=device).reshape(
            (1, 1, 1, -1),
        )
        coords_1 = nnf.interpolate(
            coords_1,
            size=(1, length_new),
            mode="bilinear",
        )
        ratios = coords_1 - coords_1.floor()
        coords_1 = coords_1.to(torch.int64)

        coords_2 = (
            torch.arange(length_old, dtype=torch.float32, device=device).reshape(
                (1, 1, 1, -1),
            )
            + 1
        )
        coords_2[:, :, :, -1] -= 1
        coords_2 = nnf.interpolate(
            coords_2,
            size=(1, length_new),
            mode="bilinear",
        )
        coords_2 = coords_2.to(torch.int64)
        return ratios, coords_1, coords_2

    orig_dtype = samples.dtype
    samples = samples.float()
    n, c, h, w = samples.shape
    h_new, w_new = (height, width)

    # linear w
    ratios, coords_1, coords_2 = generate_bilinear_data(w, w_new, samples.device)
    coords_1 = coords_1.expand((n, c, h, -1))
    coords_2 = coords_2.expand((n, c, h, -1))
    ratios = ratios.expand((n, 1, h, -1))

    pass_1 = samples.gather(-1, coords_1).movedim(1, -1).reshape((-1, c))
    pass_2 = samples.gather(-1, coords_2).movedim(1, -1).reshape((-1, c))
    ratios = ratios.movedim(1, -1).reshape((-1, 1))

    result = derp_w(pass_1, pass_2, ratios)
    result = result.reshape(n, h, w_new, c).movedim(-1, 1)

    # linear h
    ratios, coords_1, coords_2 = generate_bilinear_data(h, h_new, samples.device)
    coords_1 = coords_1.reshape((1, 1, -1, 1)).expand((n, c, -1, w_new))
    coords_2 = coords_2.reshape((1, 1, -1, 1)).expand((n, c, -1, w_new))
    ratios = ratios.reshape((1, 1, -1, 1)).expand((n, 1, -1, w_new))

    pass_1 = result.gather(-2, coords_1).movedim(1, -1).reshape((-1, c))
    pass_2 = result.gather(-2, coords_2).movedim(1, -1).reshape((-1, c))
    ratios = ratios.movedim(1, -1).reshape((-1, 1))

    result = derp_h(pass_1, pass_2, ratios)
    result = result.reshape(n, h_new, w_new, c).movedim(-1, 1)
    return result.to(orig_dtype)


def ffilter(x, threshold, scale, scales=None, strength=1.0):
    # FFT
    if isinstance(x, list):
        x = x[0]
    if not isinstance(x, torch.Tensor):
        raise TypeError("Expected tensor")
        # return x
    x_freq = fft.fftn(x.float(), dim=(-2, -1))
    x_freq = fft.fftshift(x_freq, dim=(-2, -1))

    _batch, _channels, height, width = x_freq.shape
    mask = torch.ones(x_freq.shape, device=x.device)

    crow, ccol = height // 2, width // 2
    mask[
        ...,
        crow - threshold : crow + threshold,
        ccol - threshold : ccol + threshold,
    ] = scale
    if scales:
        for scale_threshold, scale_value in scales:
            scaled_scale_value = scale_value * strength
            scale_mask = torch.ones(x_freq.shape, device=x.device)
            scale_mask[
                ...,
                crow - scale_threshold : crow + scale_threshold,
                ccol - scale_threshold : ccol + scale_threshold,
            ] = scaled_scale_value
            mask += (scale_mask - mask) * strength

    x_freq *= mask

    # IFFT
    x_freq = fft.ifftshift(x_freq, dim=(-2, -1))
    return fft.ifftn(x_freq, dim=(-2, -1)).real.to(x.dtype)
