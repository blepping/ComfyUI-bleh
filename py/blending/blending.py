from collections.abc import Callable
from typing import TypeVar

import torch

from ..tensor_manipulation.util import normalize
from .base import BlendingModes, BlendMode

BLENDING_MODES = BlendingModes()

SIMPLE_BLEND_FUNCTIONS = {
    "lerp": BlendMode(torch.lerp),
    "a_only": BlendMode(lambda a, _b, t: a * t, allow_scale=False),
    "b_only": BlendMode(lambda _a, b, t: b * t, allow_scale=False),
    # Interpolates between tensors a and b using normalized linear interpolation.
    # This definitely isn't biSLERP.
    "bislerp_wrong": BlendMode(torch.lerp, norm=normalize),
    "colorize": BlendMode(torch.lerp),
    # Interpolates between tensors a and b using cosine interpolation.
    "cosinterp": BlendMode(
        lambda a, b, t: ((a + b).sub_((a - b).mul_((t * torch.pi).cos()))).div_(2),
    ),
    # Interpolates between tensors a and b using cubic interpolation.
    "cuberp": BlendMode(
        lambda a, b, t: (b - a).mul_((3 * t**2).sub_(2 * t**3)).add_(a),
    ),
    "subtract": BlendMode(lambda a, b, t: a * t - b * t, allow_scale=False),
    "subtract_b": BlendMode(lambda a, b, t: a - b * t, allow_scale=False),
    "subtract_b_scaleup_a": BlendMode(
        lambda a, b, t: a * (1.0 + t) - b * t,
        allow_scale=False,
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
}

PHOTOSHOP_BLEND_FUNCTIONS = {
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
    "vividlight": BlendMode(
        lambda a, b, _t: torch.where(
            b <= 0.5,
            a / (1 - 2 * b + 1e-6),
            (a + 2 * b - 1) / (2 * (1 - b) + 1e-6),
        ),
        allow_scale=False,
        force_rescale=True,
    ),
}


def build_blending_modes(*args: dict) -> None:
    if BLENDING_MODES.builtins:
        return
    bf = {}
    for arg in args:
        bf |= arg
    bf |= {
        f"norm{k}": v.edited(norm=normalize)
        for k, v in bf.items()
        if k != "hslerp" and v.norm is None
    }
    bf |= {f"rev{k}": v.edited(rev=True) for k, v in bf.items()}
    BLENDING_MODES.builtins = bf


_T_MAYBE_BF = TypeVar("_T_MAYBE_BF", bound=Callable | None)


def get_blend_function(mode: _T_MAYBE_BF | str) -> _T_MAYBE_BF:
    if not isinstance(mode, str):
        return mode
    return BLENDING_MODES[mode]
