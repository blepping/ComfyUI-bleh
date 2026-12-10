import os
from collections.abc import Sequence
from functools import partial
from typing import Any, NamedTuple, Self, TypeVar

import torch
import torch.nn.functional as nnf

from ..utils import get_eps

USE_ORIG_NORMALIZE = "COMFYUI_BLEH_ORIG_NORMALIZE" in os.environ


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

    # Start with a strictly clamped base tensor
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


# Projects out orthonormal components from the base.
def strip_components(
    base: torch.Tensor,
    *args: torch.Tensor,
    dim: int | Sequence[int] | None = -1,
    normalize_components: bool = False,
    sums: list[torch.Tensor] | None = None,
    add_base: bool = True,
    scale: float = 1.0,
    eps: float | None = None,
) -> torch.Tensor:
    n_components = len(args)
    if n_components == 0 or scale == 0:
        return base.clone() if add_base else torch.zeros_like(base)
    if eps is None:
        eps = torch.finfo(base.dtype).eps * 1.25
    if dim is None:
        dim = tuple(range(0 if base.ndim < 1 else 1, base.ndim))
    elif not isinstance(dim, int):
        dim = tuple(dim)
    perp = None
    for component in args:
        multiplier = (base * component).sum(dim=dim, keepdim=True)
        if normalize_components:
            multiplier /= (component**2).sum(dim=dim, keepdim=True).clamp_min_(eps)
        if isinstance(sums, list):
            sums.append(multiplier.clone())
        eff_scale = -scale if add_base and perp is None else scale
        if eff_scale != 1:
            multiplier *= eff_scale
        perp = (
            component * multiplier
            if perp is None
            else (perp.sub_ if add_base else perp.add_)(component * multiplier)
        )
    return perp.add_(base) if add_base else perp


# Output is the parallel part of b.
def ortho_projection(a: torch.Tensor, b: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    return strip_components(b, a, add_base=False, normalize_components=True, **kwargs)


def ortho_basis(
    targets: Sequence[torch.Tensor],
    *,
    dim: Sequence[int] | int | None = None,
    threshold: float = 1e-06,
    basis: list[torch.Tensor] | None = None,
    normalize_basis: bool = False,
    **kwargs: Any,
) -> tuple[torch.Tensor, ...]:
    targets = tuple(targets)
    if not targets:
        return ()
    if not isinstance(dim, int):
        ndim = targets[0].ndim
        dim = tuple(range(0 if ndim < 1 else 1, ndim) if dim is None else dim)

    strip = partial(
        strip_components,
        dim=dim,
        add_base=True,
        normalize_components=True,
        **kwargs,
    )
    if basis is None:
        basis = []
    for target in targets:
        v = strip(target, *basis)
        norm = (v**2).sum(dim=dim, keepdim=True)
        if not (norm > threshold**2).any():
            continue
        if normalize_basis:
            v /= norm.sqrt_().clamp_min_(threshold)
        basis.append(v)
    return tuple(basis)


def ortho_basis_decompose(
    b: torch.Tensor,
    *targets: torch.Tensor,
    raw_targets: bool = False,
    raw_targets_pre_projection: bool = False,
    dim: Sequence[int] | int | None = None,
    basis: list[torch.Tensor] | None = None,
    normalize_basis: bool = False,
    **kwargs: Any,
) -> torch.Tensor:
    strip = partial(
        strip_components,
        dim=dim,
        normalize_components=True,
        add_base=False,
        **kwargs,
    )
    if raw_targets:
        if raw_targets_pre_projection:
            targets = tuple(strip(b, tv) for tv in targets)
        targets = ortho_basis(
            targets,
            dim=dim,
            basis=basis,
            normalize_basis=normalize_basis,
            **kwargs,
        )
    return strip(b, *targets)


def gramschmidt_project(
    target: torch.Tensor,
    *basis: torch.Tensor,
    **kwargs: Any,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    # Two-pass Gram-Schmidt via strip_components; assumes `basis` vectors are orthonormal (or 0).
    p1, p2 = [], []
    perp = strip_components(target, *basis, sums=p1, **kwargs)
    perp = strip_components(perp, *basis, sums=p2, **kwargs)
    coords = tuple(a.add_(b) for a, b in zip(p1, p2, strict=True))
    return perp, coords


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


if USE_ORIG_NORMALIZE:
    normalize = normalize_orig
