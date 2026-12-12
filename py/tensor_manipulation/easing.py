from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import torch

from .quantile import MatchDistroQuantiles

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
        p: torch.Tensor,
        *,
        ops: tuple[EaseFunction, ...] = (),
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
