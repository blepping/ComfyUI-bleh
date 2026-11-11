from __future__ import annotations

import contextlib
import importlib
import math
import random
from copy import deepcopy
from functools import partial, update_wrapper
from os import environ
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
import yaml
from tqdm import tqdm

from comfy import model_sampling
from comfy.k_diffusion.sampling import get_ancestral_step
from comfy.samplers import KSAMPLER, KSampler, k_diffusion_sampling

from .. import latent_utils as lutils  # noqa: TID252
from ..hypercomplex import CliffordHypercomplex  # noqa: TID252
from ..utils import get_eps  # noqa: TID252
from .misc import Wildcard

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

BLEH_PRESET_LIMIT = 16
BLEH_PRESET_COUNT = 1
with contextlib.suppress(Exception):
    BLEH_PRESET_COUNT = min(
        BLEH_PRESET_LIMIT,
        max(
            0,
            int(environ.get("COMFYUI_BLEH_SAMPLER_PRESET_COUNT", "1")),
        ),
    )


class SamplerChain(NamedTuple):
    prev: SamplerChain | None = None
    steps: int = 0
    sampler: object | None = None
    chain_sampler: Callable | None = None


class BlehInsaneChainSampler:
    RETURN_TYPES = ("SAMPLER", "BLEH_SAMPLER_CHAIN")
    CATEGORY = "sampling/custom_sampling/samplers"
    FUNCTION = "build"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sampler": ("SAMPLER",),
                "steps": ("INT", {"default": 0, "min": 0, "max": 9999}),
            },
            "optional": {
                "sampler_chain_opt": ("BLEH_SAMPLER_CHAIN",),
            },
        }

    def build(
        self,
        sampler: object | None = None,
        steps: int = 0,
        sampler_chain_opt: SamplerChain | None = None,
    ) -> tuple[KSAMPLER, SamplerChain]:
        if sampler is None:
            raise ValueError("BlehInsaneChainSampler: sampler missing")
        if steps > 0:
            chain = SamplerChain(steps=steps, sampler=sampler, prev=sampler_chain_opt)
        else:
            chain = sampler_chain_opt or SamplerChain()
        return (KSAMPLER(self.sampler, {"sampler_chain": chain}), chain)

    @classmethod
    @torch.no_grad()
    def sampler(
        cls,
        model,
        x,
        sigmas,
        *args: Any,
        disable=None,
        sampler_chain=None,
        **kwargs: Any,
    ):
        if not sampler_chain:
            return x
        chain = sampler_chain
        remaining_steps = len(sigmas) - 1
        i = 0
        progress = tqdm(total=remaining_steps, disable=disable)
        while remaining_steps > 0 and chain:
            while chain and (chain.steps == 0 or chain.sampler is None):
                chain = chain.prev
            if chain is None or chain.sampler is None:
                raise ValueError("Sampler chain didn't provide a sampler for sampling!")
            steps = min(chain.steps, remaining_steps)
            real_next = chain.prev
            while real_next and (real_next.steps == 0 or real_next.sampler is None):
                real_next = real_next.prev
            if real_next and (real_next.steps == 0 or real_next.sampler is None):
                real_next = None
            if real_next is None:
                steps = remaining_steps + 1
            start_idx = max(i - 1, i)
            end_idx = start_idx + steps
            curr_sigmas = sigmas[start_idx : end_idx + 1]
            x = chain.sampler.sampler_function(
                model,
                x,
                curr_sigmas,
                *args,
                disable=disable,
                **chain.sampler.extra_options,
                **kwargs,
            )
            i += steps
            progress.update(n=min(steps, remaining_steps))
            remaining_steps -= steps
            chain = real_next
        progress.close()
        return x


class BlehForceSeedSampler:
    DESCRIPTION = "ComfyUI has a bug where it will not set any seed if you have add_noise disabled in the sampler. This node is a workaround for that which ensures a seed alway gets set."
    RETURN_TYPES = ("SAMPLER",)
    CATEGORY = "sampling/custom_sampling/samplers"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sampler": ("SAMPLER",),
            },
            "optional": {
                "seed_offset": (
                    "INT",
                    {
                        "default": 1,
                        "min": 0,
                        "max": 200,
                        "tooltip": "Advances the RNG this many times to avoid the mistake of using the same noise for sampling as the initial noise. I recommend leaving this at 1 (or higher) but you can set it to 0. to disable",
                    },
                ),
            },
        }

    FUNCTION = "go"

    def go(self, sampler: object, seed_offset: int | None = 1) -> tuple[KSAMPLER]:
        return (
            KSAMPLER(
                update_wrapper(
                    partial(
                        self.sampler_function,
                        bleh_wrapped_sampler=sampler,
                        bleh_seed_offset=seed_offset,
                    ),
                    sampler.sampler_function,
                ),
                extra_options=sampler.extra_options.copy(),
                inpaint_options=sampler.inpaint_options.copy(),
            ),
        )

    @classmethod
    @torch.no_grad()
    def sampler_function(
        cls,
        model: object,
        x: torch.Tensor,
        *args: Any,
        extra_args: dict[str, Any] | None = None,
        bleh_wrapped_sampler: object | None = None,
        bleh_seed_offset: int | None = 1,
        **kwargs: Any,
    ):
        if not bleh_wrapped_sampler:
            raise ValueError("wrapped sampler missing!")
        seed = (extra_args or {}).get("seed")
        if seed is not None:
            random.seed(seed)
            torch.manual_seed(seed)
            for _ in range(bleh_seed_offset if bleh_seed_offset is not None else 0):
                _ = random.random()  # noqa: S311
                _ = torch.randn_like(x)
        return bleh_wrapped_sampler.sampler_function(
            model,
            x,
            *args,
            extra_args=extra_args,
            **kwargs,
        )


BLEH_PRESET = [None] * BLEH_PRESET_COUNT


def bleh_sampler_preset_wrapper(
    preset_idx,
    model,
    x,
    sigmas,
    *args: list,
    **kwargs: dict,
) -> torch.Tensor:
    if not (0 <= preset_idx < BLEH_PRESET_COUNT):
        raise ValueError("Bleh sampler preset out of range")
    preset = BLEH_PRESET[preset_idx]
    if preset is None:
        errstr = f"Cannot use bleh_preset_{preset_idx} - present not defined. Ensure BlehSetSamplerPreset runs before sampling."
        raise RuntimeError(errstr)
    sampler, override_sigmas = preset
    if override_sigmas is not None:
        sigmas = override_sigmas.detach().clone().to(sigmas)
    return sampler.sampler_function(
        model,
        x,
        sigmas,
        *args,
        **sampler.extra_options,
        **kwargs,
    )


def add_sampler_presets():
    if BLEH_PRESET_COUNT < 1:
        return
    for idx in range(BLEH_PRESET_COUNT):
        key = f"bleh_preset_{idx}"
        if key in KSampler.SAMPLERS:
            print(
                f"\n** ComfyUI-bleh: Warning: {key} already exists in sampler list, skipping adding preset samplers.",
            )
            if idx == 0:
                return
            break
        KSampler.SAMPLERS.append(key)
        setattr(
            k_diffusion_sampling,
            f"sample_{key}",
            partial(bleh_sampler_preset_wrapper, idx),
        )
    importlib.reload(k_diffusion_sampling)


class BlehSetSamplerPreset:
    WILDCARD = Wildcard("*")
    DESCRIPTION = "This node allows setting a custom sampler as a preset that can be selected in nodes that don't support custom sampling (FaceDetailer for example). This node needs to run at least once with any preset changes before actual sampling begins. The any_input input acts as a passthrough so you can do something like pass your model or latent through before you start sampling to ensure the node runs. You can also connect something like an integer or string to the dummy_opt input and change it to force the node to run again. The number of presets can be adjusted (and the whole feature disabled if desired) by setting the environment variable COMFYUI_BLEH_SAMPLER_PRESET_COUNT. WARNING: Since the input and output are wildcards, this bypasses ComfyUI's normal type checking. Make sure you connect the output to something that actually accepts the input type."
    RETURN_TYPES = (WILDCARD,)
    OUTPUT_TOOLTIPS = (
        "This just returns the value of any_input unchanged. WARNING: ComfyUI's normal typechecking is disabled here, make sure you connect this output to something that allows the input type.",
    )
    CATEGORY = "hacks"
    NOT_IDEMPOTENT = True
    FUNCTION = "go"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sampler": ("SAMPLER", {"tooltip": "Sampler to use for this preset."}),
                "any_input": (
                    cls.WILDCARD,
                    {
                        "tooltip": "This input is simply returned as the output. Note: Make sure you connect this node's output to something that supports input connected here.",
                    },
                ),
                "preset": (
                    "INT",
                    {
                        "min": -1,
                        "max": BLEH_PRESET_COUNT - 1,
                        "default": 0 if BLEH_PRESET_COUNT > 0 else -1,
                        "tooltip": "Preset index to set. If set to -1, no preset assignment will be done. The number of presets can be adjusted, see the README.",
                    },
                ),
                "discard_penultimate_sigma": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Advanced option to allow discarding the penultimate sigma. May be needed for some samplers like dpmpp_3m_sde - if it seems like the generation has a bunch of noise added at the very last step then you can try enabling this. Note: Cannot be used when override sigmas are attached.",
                    },
                ),
            },
            "optional": {
                "override_sigmas_opt": (
                    "SIGMAS",
                    {
                        "tooltip": "Advanced option that allows overriding the sigmas used for sampling. Note: Cannot be used with discard_penultimate_sigma. Also this cannot control the noise added by the sampler, so if the schedule used by the sampler starts on a different sigma than the override you will likely run into issues.",
                    },
                ),
                "dummy_opt": (
                    cls.WILDCARD,
                    {
                        "tooltip": "This input can optionally be connected to any value as a way to force the node to run again on demand. See the README.",
                    },
                ),
            },
        }

    @classmethod
    def go(
        cls,
        *,
        sampler,
        any_input,
        preset,
        discard_penultimate_sigma,
        override_sigmas_opt: torch.Tensor | None = None,
        dummy_opt=None,  # noqa: ARG003
    ):
        if not (0 <= preset < BLEH_PRESET_COUNT):
            return (any_input,)
        if discard_penultimate_sigma and override_sigmas_opt is not None:
            raise ValueError(
                "BlehSetSamplerPreset: Cannot override sigmas and also enable discard penultimate sigma",
            )
        dps_samplers = getattr(KSampler, "DISCARD_PENULTIMATE_SIGMA_SAMPLERS", None)
        if dps_samplers is not None:
            key = f"bleh_preset_{preset}"
            if discard_penultimate_sigma:
                dps_samplers.update(key)
            else:
                dps_samplers -= {key}
        sigmas = (
            None
            if override_sigmas_opt is None
            else override_sigmas_opt.detach().clone().cpu()
        )
        BLEH_PRESET[preset] = (deepcopy(sampler), sigmas)
        return (any_input,)


class BlehCFGInitSampler:
    DESCRIPTION = "Sampler wrapper that allows skipping some number of initial steps, similar to CFGZeroStar zero-init."
    RETURN_TYPES = ("SAMPLER",)
    CATEGORY = "sampling/custom_sampling/samplers"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sampler": (
                    "SAMPLER",
                    {
                        "tooltip": "Connect the sampler you want to wrap here. It will be called to sample as normal after the configured number of skipped steps.",
                    },
                ),
                "steps": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 9999.0,
                        "tooltip": "Number of steps to skip before sampling. You can use a fractional value here, but it may not work well. Whole skipped steps do not require a model call.",
                    },
                ),
                "mode": (
                    ("zero", "afs", "afs_flow_hack", "scale_down"),
                    {
                        "default": "zero",
                        "tooltip": "zero: Works like CFGZeroStar zero init (just skips steps).\nafs: Analytical first step mode. A method of scaling down the initial noise to match skipped steps.\nafs_hack: A version of AFS mode that may work better for flow models.\nscale_down: The simplest approach to scaling down the latent to match the skipped steps.",
                    },
                ),
            },
        }

    FUNCTION = "go"

    def go(
        self,
        *,
        sampler: object,
        steps: float,
        mode: str,
    ) -> tuple[KSAMPLER]:
        if steps == 0:
            return (sampler,)
        sampler_function = update_wrapper(
            partial(
                self.sampler_function,
                bleh_ci_wrapped_sampler=sampler,
                bleh_ci_mode=mode,
                bleh_ci_steps=steps,
            ),
            sampler.sampler_function,
        )
        return (
            KSAMPLER(
                sampler_function,
                extra_options=sampler.extra_options.copy(),
                inpaint_options=sampler.inpaint_options.copy(),
            ),
        )

    @staticmethod
    def sampler_function(
        model: object,
        x: torch.Tensor,
        sigmas: torch.Tensor,
        *args: Any,
        extra_args: dict[str, Any] | None = None,
        bleh_ci_wrapped_sampler: object | None = None,
        bleh_ci_mode: str = "zero",
        bleh_ci_steps: float = 0,
        **kwargs: Any,
    ) -> torch.Tensor:
        if not bleh_ci_wrapped_sampler:
            raise ValueError("Wrapped sampler missing!")
        sigmas = sigmas.clone()
        whole_steps = int(bleh_ci_steps)
        steps = math.ceil(bleh_ci_steps)
        step_fraction = bleh_ci_steps - whole_steps
        for idx in range(steps if bleh_ci_mode != "zero" else 0):
            sigma, sigma_next = sigmas[idx : idx + 2]
            dt = sigma_next - sigma
            if idx == whole_steps:
                dt *= step_fraction
            # From https://arxiv.org/abs/2210.05475
            if bleh_ci_mode == "afs":
                d = x / (1.0 + sigma**2) ** 0.5
            elif bleh_ci_mode == "afs_flow_hack":
                d = x / ((1.0 + (sigma * 10.0) ** 2) ** 0.5) / 10.0
            elif bleh_ci_mode == "scale_down":
                d = x / sigma
            else:
                raise ValueError("Bad CFG init mode")
            x = x + d * dt

        if steps > 0 and step_fraction != 0:
            sigmas[whole_steps] += (sigmas[steps] - sigmas[whole_steps]) * step_fraction

        return bleh_ci_wrapped_sampler.sampler_function(
            model,
            x,
            sigmas[whole_steps:],
            *args,
            extra_args=extra_args,
            **kwargs,
        )


def tupleize(val, *, fixup: Callable | None = None):
    if isinstance(val, dict):
        return {k: tupleize(v, fixup=fixup) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return tuple(tupleize(v, fixup=fixup) for v in val)
    return val if fixup is None else fixup(val)


class ButcherTableau(NamedTuple):
    a: Sequence[Sequence]  # stage coefficients
    b: Sequence  # final weights
    c: Sequence  # time coefficients

    @staticmethod
    def fixup_ratio(val: str | float) -> float:
        if isinstance(val, float):
            return val
        if isinstance(val, int):
            return float(val)
        if isinstance(val, str):
            vs = val.split("/")
            if len(vs) != 2:
                raise ValueError("String values must be in the format number/number")
            return float(vs[0]) / float(vs[1])
        raise ValueError("Values must be float or string in the format number/number")

    @classmethod
    def from_dict(cls, d: dict) -> ButcherTableau:
        if "a" not in d or "b" not in d or "c" not in d:
            raise ValueError("Missing keys, requires a, b and c")
        return ButcherTableau(
            **{k: tupleize(d[k], fixup=cls.fixup_ratio) for k in ("a", "b", "c")},
        )


TABLEAU_PRESETS = {
    "euler": ButcherTableau(
        a=((0.0,),),
        b=(1.0,),
        c=(0.0,),
    ),
    "heun": ButcherTableau(
        a=((0.0,), (1.0,)),
        b=(0.5, 0.5),
        c=(0.0, 1.0),
    ),
    "rk3": ButcherTableau(
        a=(
            (),
            (0.5,),
            (-1.0, 2.0),
        ),
        b=(1 / 6, 2 / 3, 1 / 6),
        c=(0.0, 0.5, 1.0),
    ),
    "kutta3": ButcherTableau(
        a=(
            (0.0,),
            (0.5,),
            (-1.0, 2.0),
        ),
        b=(1 / 6, 2 / 3, 1 / 6),
        c=(0.0, 0.5, 1.0),
    ),
    "bosh3": ButcherTableau(
        a=(
            (0.0,),
            (0.5,),
            (0.0, 0.75),
            (2 / 9, 1 / 3, 4 / 9),
        ),
        b=(2 / 9, 1 / 3, 4 / 9, 0.0),
        c=(0.0, 0.5, 0.75, 1.0),
    ),
    # 2-Stage Optimal Error Bound
    "ralston": ButcherTableau(
        a=((0.0,), (2.0 / 3.0,)),
        b=(0.25, 0.75),
        c=(0.0, 2.0 / 3.0),
    ),
    # Classical 4th-Order Runge-Kutta
    "rk4": ButcherTableau(
        a=(
            (0.0,),
            (0.5,),
            (0.0, 0.5),
            (0.0, 0.0, 1.0),
        ),
        b=(1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0),
        c=(0.0, 0.5, 0.5, 1.0),
    ),
    # 3/8-Rule 4th-Order
    "rk4_38": ButcherTableau(
        a=(
            (0.0,),
            (1.0 / 3.0,),
            (-1.0 / 3.0, 1.0),
            (1.0, -1.0, 1.0),
        ),
        b=(0.125, 0.375, 0.375, 0.125),
        c=(0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0),
    ),
}


class CliffordHyperSampler(NamedTuple):
    eta: float = 1.0
    s_noise: float = 1.0
    step_dim: int = 1
    noise_dim: int = 1
    # One of pred, pred_scaled, derivative, image, step
    noise_phase: str = "pred"
    step_scale: float = 1.0
    step_blend_function: Callable | None = None
    noise_blend_function: Callable | None = None
    noise_blend: float = 1.0
    noise_nullspace_mode: bool = False
    sampler_mode: str = "euler"
    step_split_sign: bool = False
    noise_split_sign: bool = False
    multistep_holonomy_scale: float = 0.2
    multistep_angular_scale: float = 1.0
    multistep_speed_scale: float = 1.0
    heun_alpha: float = 1.0
    heun_blend_ratio: float = 0.5
    tableau: ButcherTableau | None = None
    # Factory initially, replaced with an actually sampler in __call__.
    noise_vector: Callable | None = None
    noise_angle: Callable | None = None
    nested_shapes: tuple[tuple[int, ...], ...] = ()
    nested_lengths: tuple[int, ...] = ()

    def to_hyper(
        self,
        tensor: torch.Tensor,
        *,
        for_step: bool = True,
        eps: float | None = None,
    ) -> CliffordHypercomplex:
        eps = get_eps(ref=tensor, eps=eps)
        return CliffordHypercomplex(
            tensor,
            target_dim=self.step_dim if for_step else self.noise_dim,
            split_sign=self.step_split_sign if for_step else self.noise_split_sign,
            eps=eps,
        )

    def apply_rotor_noise(
        self,
        hx: CliffordHypercomplex,
        *,
        sigma_up: float | torch.Tensor,
        noise_vector: torch.Tensor | None = None,
        noise_angle: torch.Tensor | None = None,
        hnull: CliffordHypercomplex | tuple[CliffordHypercomplex, ...] = (),
        eps: float = 1e-6,
    ) -> CliffordHypercomplex:
        # Applies pure isotropic rotational turbulence without altering energy.
        if isinstance(sigma_up, torch.Tensor):
            sigma_up = sigma_up.mean().item()
        if abs(sigma_up) <= 0.0:
            return hx

        dim = self.noise_dim
        if noise_vector is not None:
            noise_vector = noise_vector.movedim(dim, -1)
        if noise_angle is not None:
            noise_angle = noise_angle.movedim(dim, -1)[..., :1]
        v_hx = hx.vector_tensor

        # Sample a random direction orthogonal to the input
        rand_vec = noise_vector if noise_vector is not None else torch.randn_like(v_hx)
        # Gram-Schmidt: strip the vector along components
        if isinstance(hnull, CliffordHypercomplex):
            hnull = (hnull,)
        rand_perp = rand_vec.clone()
        for idx, hcomponent in enumerate((hx, *hnull)):
            component_vt = hcomponent.vector_tensor
            component_norm = torch.linalg.norm(
                component_vt,
                dim=-1,
                keepdim=True,
            ).clamp_min_(eps)
            component = component_vt / component_norm
            rand_perp -= (rand_vec * component).sum(dim=-1, keepdim=True) * component
            if idx == 0:
                u, norm_v = component, component_norm
        v_ortho = rand_perp / rand_perp.norm(dim=-1, keepdim=True).clamp_min(eps)

        # Angular noise standard deviation
        # Angle is calibrated such that for small angles, ||x * sin(theta)|| ~ sigma_up
        angle_rad = (
            noise_angle
            if noise_angle is not None
            else torch.randn(
                (*v_hx.shape[:-1], 1),
                device=hx.vector.device,
                dtype=hx.vector.dtype,
            )
        )
        angle_rad *= (sigma_up * self.s_noise) / norm_v

        # Construct random rotor: R = cos(theta) + sin(theta) * (u ^ v_ortho)
        rotor = hx._build_from_ref(  # noqa: SLF001
            scalar=angle_rad.cos(),
            vector=torch.zeros_like(v_hx),
            bivector_val=angle_rad.sin_(),
            blade_u=u,
            blade_v=v_ortho,
            is_rotor=True,
        )

        return hx * rotor

    def rotor_noise(
        self,
        x: torch.Tensor | CliffordHypercomplex,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
        *,
        noise_sampler: Callable | None = None,
        nullspace_reference: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if isinstance(x, CliffordHypercomplex):
            x = x.extract(fold_scalar=False)
        if self.eta <= 0:
            return x

        hx = self.to_hyper(x, for_step=False)
        hnull = (
            ()
            if nullspace_reference is None or not self.noise_nullspace_mode
            else hx.promote(nullspace_reference)
        )
        sigma_up = get_ancestral_step(sigma, sigma_next, eta=self.eta)[1]
        ns1 = self.noise_vector or noise_sampler
        ns2 = self.noise_angle or noise_sampler
        noise_vector = None if ns1 is None else ns1(sigma, sigma_next)
        noise_angle = None if ns2 is None else ns2(sigma, sigma_next)
        return self.apply_rotor_noise(
            hx,
            sigma_up=sigma_up,
            noise_vector=noise_vector,
            noise_angle=noise_angle,
            hnull=hnull,
        ).extract(fold_scalar=False)

    def heun_derivative(
        self,
        d1: torch.Tensor,
        d2: torch.Tensor,
        *,
        blend_ratio: float = 0.5,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        # Combines two tangent vectors along their geodesic rotor arc
        # with exact speed interpolation and zero chord shortening.

        # 1. Speeds
        norm_1 = torch.linalg.norm(
            d1,
            dim=self.step_dim,
            keepdim=True,
        ).clamp_min(eps)
        norm_2 = torch.linalg.norm(
            d2,
            dim=self.step_dim,
            keepdim=True,
        ).clamp_min(eps)
        target_speed = torch.lerp(norm_1, norm_2, blend_ratio)

        # 2. Strict Unit Directions
        u1 = d1 / norm_1
        u2 = d2 / norm_2
        hu1 = self.to_hyper(u1)
        hu2 = hu1.promote(u2)

        # 3. Unit Rotor (~u1 * u2 has norm 1.0 identically)
        rel_rotor = ~hu1 * hu2
        interp_rotor = rel_rotor**blend_ratio

        # 4. Rotate u1 along the geodesic and scale by target speed
        u_rotated = (hu1 * interp_rotor).extract(fold_scalar=False)
        return u_rotated * target_speed

    def heun_step(
        self,
        idx: int,
        x: torch.Tensor,
        *,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
        model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        callback: Callable,
        noise_sampler: Callable | None = None,
        eps: float = 1e-6,
        **_kwargs: Any,
    ) -> torch.Tensor:
        s_curr = sigma.mean().item() if isinstance(sigma, torch.Tensor) else sigma
        s_next = (
            sigma_next.mean().item()
            if isinstance(sigma_next, torch.Tensor)
            else sigma_next
        )
        dt = s_next - s_curr

        # Configurable evaluation point and blend ratio
        # Default: standard Heun (alpha=1.0, blend=0.5)
        # Ralston's optimal: alpha = 2/3 (~0.6667), blend = 0.75
        alpha = self.heun_alpha
        blend_ratio = self.heun_blend_ratio

        # --- 1. Predictor Step ---
        denoised_1 = model(x, sigma)
        callback(idx, sigma, x, denoised_1)
        if sigma_next.abs() < eps:
            return denoised_1

        d1 = (x - denoised_1).div_(s_curr)

        # Substep intermediate evaluation
        dt_stage = dt * alpha
        sigma_mid = s_curr + dt_stage
        x_pred = (d1 * dt_stage).add_(x)

        # --- 2. Corrector Step ---
        sigma_mid_tensor = (
            torch.tensor(sigma_mid, device=sigma.device, dtype=sigma.dtype)
            if isinstance(sigma, torch.Tensor)
            else sigma_mid
        )
        denoised_2 = model(x_pred, sigma_mid_tensor)
        d2 = (x_pred - denoised_2).div_(sigma_mid)

        # Geodesic blend of the two tangent derivatives
        d_curved = self.heun_derivative(d1, d2, blend_ratio=blend_ratio)

        return self.euler_step(
            idx,
            x,
            sigma=sigma,
            sigma_next=sigma_next,
            denoised=d_curved.mul_(-sigma).add_(x),
            noise_sampler=noise_sampler,
            callback=callback,
            model=model,
        )

    def multistep_legacy_steering(
        self,
        *,
        x: torch.Tensor,
        d_curr: torch.Tensor,
        dt: float,
        state: tuple[torch.Tensor, float] | None = None,
        sigma: torch.Tensor | float,
        use_derivative: bool = False,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        if state is None or abs(state[1]) < eps:
            return d_curr

        latent_prev, dt_prev = state
        d_prev = latent_prev if use_derivative else (x - latent_prev).div_(sigma)
        # d_prev, dt_prev = state
        # --- Clifford Angular Extrapolation ---
        hd_prev = self.to_hyper(d_prev)
        hd_curr = hd_prev.promote(d_curr)

        # 1. Step ratio between intervals
        step_ratio = dt / dt_prev

        # 2. Extract the Rotor that turned d_prev into d_curr
        # This represents the trajectory's angular momentum
        r_turn = ~hd_prev * hd_curr

        # 3. Predict the forward curvature over the next step
        # Rotating halfway into the new step (0.5 * step_ratio) gives 2nd-order accuracy
        r_forward = r_turn ** (0.5 * step_ratio)

        # 4. Steer the current derivative forward along the manifold arc!
        d_rotated = hd_curr * r_forward
        unit_d = d_rotated / d_rotated.norm()

        # 5. Extrapolate speed (magnitude) independently without distorting angle
        speed_curr = hd_curr.norm()
        speed_prev = hd_prev.norm()
        speed_accel = (speed_curr - speed_prev) * (0.5 * step_ratio)
        target_speed = (speed_curr + speed_accel).clamp_min_(eps)

        # Reconstruct the curved derivative
        return (unit_d * target_speed).extract(fold_scalar=False)

    def multistep_legacy_step(
        self,
        idx: int,
        x: torch.Tensor,
        *,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
        model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        callback: Callable,
        state: tuple[torch.Tensor, float] | None = None,
        noise_sampler: Callable | None = None,
        use_derivative: bool = False,
        eps: float = 1e-6,
        **_kwargs: Any,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, float]:
        # Clifford Multistep (Adams-Bashforth) Step:
        # Achieves 2nd-order curved trajectory accuracy using only ONE model call per step
        # by extrapolating the angular rotor velocity from history.
        s_curr = sigma.mean().item() if isinstance(sigma, torch.Tensor) else sigma
        s_next = (
            sigma_next.mean().item()
            if isinstance(sigma_next, torch.Tensor)
            else sigma_next
        )
        dt = s_next - s_curr

        denoised = model(x, sigma)
        callback(idx, sigma, x, denoised)
        if sigma_next.abs() < eps:
            return denoised

        # Current derivative (velocity)
        d_curr = (x - denoised).div_(s_curr)
        d_steer = self.multistep_legacy_steering(
            x=x,
            d_curr=d_curr,
            dt=dt,
            sigma=s_curr,
            state=state,
            eps=eps,
        )

        x_next = self.euler_step(
            idx,
            x,
            sigma=sigma,
            sigma_next=sigma_next,
            denoised=d_steer.mul_(-sigma).add_(x),
            noise_sampler=noise_sampler,
            callback=callback,
            model=model,
        )

        return x_next, (d_curr if use_derivative else denoised), dt

    def multistep_steering(
        self,
        *,
        x: torch.Tensor,
        denoised_curr: torch.Tensor,
        dt: float,
        state: tuple[torch.Tensor, float, Any] | None = None,
        eps: float = 1e-6,
    ) -> tuple[torch.Tensor, CliffordHypercomplex | None]:
        # Geometric DPM-Solver++ steering with Holonomy / Curvature Correction.
        # Operates strictly on the displacement ray to clean predictions (x0) to
        # eliminate noise-derivative stiffness.

        # Ray from current x to current clean prediction
        v_curr = x - denoised_curr
        norm_curr = torch.linalg.norm(
            v_curr,
            dim=self.step_dim,
            keepdim=True,
        ).clamp_min(eps)
        u_curr_tensor = v_curr / norm_curr
        hu_curr = self.to_hyper(u_curr_tensor)

        if state is None or abs(state[1]) < eps:
            # First step: no history available
            return denoised_curr, None

        hscale = self.multistep_holonomy_scale
        ascale = self.multistep_angular_scale
        sscale = self.multistep_speed_scale

        denoised_prev, dt_prev, r_turn_prev = state

        # Ray from CURRENT x to PREVIOUS clean prediction
        v_prev = x - denoised_prev
        norm_prev = torch.linalg.norm(
            v_prev,
            dim=self.step_dim,
            keepdim=True,
        ).clamp_min(eps)
        u_prev_tensor = v_prev / norm_prev
        hu_prev = hu_curr.promote(u_prev_tensor)

        # 1. Turn rotor from prev line-of-sight to curr line-of-sight (Unit Rotor)
        r_turn = ~hu_prev * hu_curr
        step_ratio = dt / dt_prev

        # 2. Holonomy / Curvature Correction (Idea B)
        # If we have two consecutive turns (3 steps), check for non-commutative plane twisting
        if r_turn_prev is not None and hscale != 0.0:
            r1 = r_turn_prev
            r2 = r_turn

            # 1. Trace the closed loop through both rotation planes
            u_loop = hu_curr * r2
            u_loop = u_loop * r1
            u_loop = u_loop * ~r2
            u_loop = u_loop * ~r1

            # 2. Extract the true holonomy rotor between hu_curr and u_loop (vector * vector -> ROTOR)
            r_holo = (~hu_curr * u_loop) ** hscale

            # 3. Apply the holonomy correction to hu_curr (vector * rotor -> VECTOR)
            hu_curr = hu_curr * r_holo

        # 3. Angular Momentum Extrapolation along the manifold
        r_forward = r_turn ** (0.5 * step_ratio * ascale)
        hu_steered = hu_curr * r_forward

        # 4. Independent Speed (Norm) Extrapolation
        speed_accel = (norm_curr - norm_prev) * (0.5 * step_ratio * sscale)
        target_speed = (norm_curr + speed_accel).clamp_min(eps)

        # 5. Reconstruct steered clean target
        u_steered = hu_steered.extract(fold_scalar=False)
        denoised_steered = u_steered.mul_(-target_speed).add_(x)

        return denoised_steered, r_turn

    def multistep_step(
        self,
        idx: int,
        x: torch.Tensor,
        *,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
        model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        callback: Callable,
        state: tuple[torch.Tensor, float, CliffordHypercomplex | None] | None = None,
        noise_sampler: Callable | None = None,
        eps: float = 1e-6,
        **_kwargs: Any,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, float, Any]:
        s_curr = sigma.mean().item() if isinstance(sigma, torch.Tensor) else sigma
        s_next = (
            sigma_next.mean().item()
            if isinstance(sigma_next, torch.Tensor)
            else sigma_next
        )
        dt = s_next - s_curr

        denoised = model(x, sigma)
        callback(idx, sigma, x, denoised)
        if sigma_next.abs() < eps:
            return denoised

        # Steer the clean destination using Clifford angular extrapolation
        denoised_steered, r_turn = self.multistep_steering(
            x=x,
            denoised_curr=denoised,
            dt=dt,
            state=state,
            eps=eps,
        )

        # Advance using the steered target
        x_next = self.euler_step(
            idx,
            x,
            sigma=sigma,
            sigma_next=sigma_next,
            denoised=denoised_steered,
            noise_sampler=noise_sampler,
            callback=callback,
            model=model,
        )

        # Save state: (clean prediction, dt, current turn rotor)
        return x_next, denoised, dt, r_turn

    def euler_step(
        self,
        idx: int,
        x: torch.Tensor,
        *,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
        model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        denoised: torch.Tensor | None = None,
        callback: Callable,
        noise_sampler: Callable | None = None,
        eps: float = 1e-6,
        **_kwargs: Any,
    ) -> torch.Tensor:
        sbf = self.step_blend_function or torch.lerp
        if denoised is None:
            denoised = model(x, sigma)
            callback(idx, sigma, x, denoised)
        if sigma_next.abs() < eps:
            return denoised
        if self.step_scale != 1.0:
            sigma_next = sigma - (sigma - sigma_next) * self.step_scale
            if sigma_next <= eps:
                return denoised
        x_ratio = sigma_next / sigma
        need_base = self.eta <= 0 or self.noise_blend_function or self.noise_blend != 1
        base_step = sbf(denoised, x, x_ratio) if need_base else None
        if self.eta <= 0:
            return base_step

        nf = self.noise_phase
        if nf == "image":
            denoised = self.rotor_noise(
                denoised,
                sigma,
                sigma_next,
                noise_sampler=noise_sampler,
            )
        if nf in {"pred", "pred_scaled", "derivative"}:
            pred = x - denoised
            if nf == "pred_scaled":
                pred /= sigma
            elif nf == "derivative":
                pred *= sigma - sigma_next  # / sigma
            noised = self.rotor_noise(
                pred,
                sigma,
                sigma_next,
                noise_sampler=noise_sampler,
            )
            if nf == "pred":
                x = noised.add_(denoised)
            elif nf == "pred_scaled":
                x = noised.mul_(sigma).add_(denoised)
            elif nf == "derivative":
                x = noised.sub_(pred).add_(x)

        x_next = sbf(denoised, x, x_ratio)
        if nf == "step":
            x_next = self.rotor_noise(
                x_next,
                sigma,
                sigma_next,
                noise_sampler=noise_sampler,
            )
        if base_step is not None:
            x_next = (self.noise_blend_function or sbf)(
                base_step,
                x_next,
                self.noise_blend,
            )
        return x_next

    def geodesic_combine(
        self,
        vectors: list[torch.Tensor],
        weights: Sequence[float],
        eps: float = 1e-6,
    ) -> torch.Tensor:
        # Combines an arbitrary number of velocity/derivative vectors geodesically
        # using sequential Clifford rotor transport. Eliminates speed-sag / chord shrinkage.

        active = tuple(
            (-v if w < 0 else v, abs(w))
            for v, w in zip(vectors, weights, strict=True)
            if abs(w) > 1e-07
        )

        if not active:
            return torch.zeros_like(vectors[0])
        if len(active) == 1:
            return active[0][0] * active[0][1]

        # 1. Speeds & Total Target Norm
        speeds = [
            torch.linalg.norm(v, dim=self.step_dim, keepdim=True).clamp_min_(eps)
            for v, _ in active
        ]
        # In geodesic integration, total speed preserves the exact weighted sum of norms
        total_speed = sum(w * s for (_, w), s in zip(active, speeds, strict=True))

        # 2. Sequential Geodesic Parallel Transport of unit directions
        u_curr = active[0][0] / speeds[0]
        hu_curr = self.to_hyper(u_curr)
        cum_w = active[0][1]

        for (v_next, w_next), s_next in zip(active[1:], speeds[1:], strict=True):
            u_next = v_next / s_next
            hu_next = hu_curr.promote(u_next)

            # Unit relative rotor from current composite direction to next direction
            rel_rotor = ~hu_curr * hu_next
            t = w_next / (cum_w + w_next)

            # Geodesic SLERP on the hypersphere
            hu_curr = hu_curr * (rel_rotor**t)
            cum_w += w_next

        # 3. Reconstruct combined vector: unit geodesic direction * total speed
        unit_dir = hu_curr.extract(fold_scalar=False)
        return unit_dir * total_speed

    def butcher_tableau_step(
        self,
        idx: int,
        x: torch.Tensor,
        *,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
        model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        callback: Callable,
        noise_sampler: Callable | None = None,
        eps: float = 1e-6,
        **_kwargs: Any,
    ) -> torch.Tensor:
        # Arbitrary-Order Geodesic Butcher Tableau Step (Lie-Runge-Kutta).

        # Evaluates arbitrary multi-stage methods (RK4, Midpoint, Ralston, 3/8-rule, etc.)
        # on the Clifford hypersphere manifold.
        tableau = self.tableau
        if tableau is None:
            raise ValueError("Missing tableau")

        s_curr = sigma.mean().item() if isinstance(sigma, torch.Tensor) else sigma
        s_next = (
            sigma_next.mean().item()
            if isinstance(sigma_next, torch.Tensor)
            else sigma_next
        )
        dt = s_next - s_curr

        ks: list[torch.Tensor] = []
        n_stages = len(tableau.c)

        for i in range(n_stages):
            ci = tableau.c[i]
            sigma_stage = s_curr + ci * dt
            sigma_stage_tensor = (
                torch.tensor(sigma_stage, device=x.device, dtype=x.dtype)
                if isinstance(sigma, torch.Tensor)
                else sigma_stage
            )

            if i == 0:
                x_stage = x
            else:
                # Geodesically combine previous stage derivatives for this stage
                a_row = tableau.a[i]
                d_stage = self.geodesic_combine(ks, a_row, eps=eps)
                x_stage = x + d_stage * dt

            # Model evaluation at this stage
            denoised_stage = model(x_stage, sigma_stage_tensor)
            if i == 0:
                callback(idx, sigma, x, denoised_stage)
                if sigma_next.abs() < eps:
                    return denoised_stage

            # Derivative k_i = (x_stage - denoised_stage) / sigma_stage
            k_i = (x_stage - denoised_stage).div_(max(abs(sigma_stage), eps))
            ks.append(k_i)

        # Combine all stages using final weights b geodesically
        d_final = self.geodesic_combine(ks, tableau.b, eps=eps)

        # Step to destination
        return self.euler_step(
            idx,
            x,
            sigma=sigma,
            sigma_next=sigma_next,
            denoised=d_final.mul_(-sigma).add_(x),
            noise_sampler=noise_sampler,
            callback=callback,
            model=model,
        )

    def __call__(
        self,
        model: Callable[..., torch.Tensor],
        x: torch.Tensor,
        sigmas: torch.Tensor,
        *,
        extra_args: dict[str, Any] | None = None,
        callback: Callable | None = None,
        disable: bool | None = None,
        noise_sampler: Callable | None = None,
        **_kwargs: Any,
    ) -> torch.Tensor:
        s_in = x.new_ones((x.shape[0],))
        if extra_args is None:
            extra_args = {}
        from comfy.utils import model_trange  # noqa: PLC0415

        callback_orig = callback
        nested_shapes = getattr(model.inner_model.inner_model, "latent_shapes", None)
        if not nested_shapes:
            nested_shapes = (tuple(x.shape),)
        else:
            nested_shapes = tuple(tuple(shp) for shp in nested_shapes)
        nest_length = len(nested_shapes)
        nested_lengths = tuple(math.prod(shp[1:]) for shp in nested_shapes)
        if nest_length > 2:
            raise ValueError("Cannot handle more than 2 nested latent parts")
        if nest_length == 2:
            x_rest = x[..., nested_lengths[0] :].clone()
            x = x[..., : nested_lengths[0]].clone().reshape(-1, *nested_shapes[0][1:])
        else:
            x_rest = None
        denoised_rest = None
        sigma = None
        is_flow = isinstance(
            model.inner_model.inner_model.model_sampling,
            model_sampling.CONST,
        )
        effself = self._replace(
            nested_shapes=nested_shapes,
            nested_lengths=nested_lengths,
        )
        filtered_sigmas = sigmas[sigmas > 0]
        sigma_min, sigma_max = filtered_sigmas.min(), filtered_sigmas.max()
        if self.noise_vector is not None:
            effself = effself._replace(
                noise_vector=self.noise_vector.make_noise_sampler(
                    x,
                    sigma_min=sigma_min,
                    sigma_max=sigma_max,
                    seed=extra_args.get("seed"),
                    cpu=False,
                ),
            )
            noise_sampler = None
        if self.noise_angle is not None:
            dim = self.noise_dim if self.noise_dim >= 0 else x.ndim + self.noise_dim
            effself = effself._replace(
                noise_angle=self.noise_angle.make_noise_sampler(
                    x[
                        tuple(
                            slice(None, 1 if d == dim else None) for d in range(x.ndim)
                        )
                    ],
                    sigma_min=sigma_min,
                    sigma_max=sigma_max,
                    seed=extra_args.get("seed"),
                    cpu=False,
                ),
            )

        step_handlers = {
            "euler": effself.euler_step,
            "heun": effself.heun_step,
            "multistep": effself.multistep_step,
            "multistep_legacy": effself.multistep_legacy_step,
            "multistep_legacy_derivative": partial(
                effself.multistep_legacy_step,
                use_derivative=True,
            ),
            "tableau": effself.butcher_tableau_step,
        }
        step_function = step_handlers.get(self.sampler_mode)
        if step_function is None:
            raise ValueError("Bad sampler mode")

        if x_rest is None:

            def model_(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
                return model(x, sigma * s_in, **extra_args)
        else:
            # Killl meeeee...
            def model_(x: torch.Tensor, sigma_curr: torch.Tensor) -> torch.Tensor:
                nonlocal x_rest, denoised_rest
                scurr_i = sigma_curr.mean()
                s_i = sigma.mean()
                if denoised_rest is not None and scurr_i < s_i:
                    # Denoise from current step sigma to model eval sigma.
                    xr = torch.lerp(denoised_rest, x_rest, s_i / scurr_i)
                else:
                    xr = x_rest
                x_in = torch.cat((x.reshape(x.shape[0], 1, -1), xr), dim=-1)
                result = model(x_in, sigma * s_in, **extra_args)
                denoised = result[..., : nested_lengths[0]].reshape(x.shape)
                if denoised_rest is None:
                    denoised_rest = result[..., nested_lengths[0] :]
                return denoised

            if noise_sampler is not None:
                noise_sampler_orig = noise_sampler

                def noise_sampler(*args: Any, **kwargs: Any) -> torch.Tensor:
                    noise = noise_sampler_orig(*args, **kwargs)
                    return (
                        noise
                        if noise.shape == x.shape
                        else noise[..., : nested_lengths[0]].reshape(
                            noise.shape[0],
                            *x.shape[1:],
                        )
                    )

        def callback(
            idx: int,
            sigma: torch.Tensor,
            x: torch.Tensor,
            denoised: torch.Tensor,
        ) -> None:
            if callback_orig is None:
                return
            if x_rest is not None:
                x = torch.cat((x.flatten(1).unsqueeze(1), x_rest), dim=-1)
            if denoised_rest is not None:
                denoised = torch.cat(
                    (denoised.flatten(1).unsqueeze(1), denoised_rest),
                    dim=-1,
                )
            callback_orig(
                {
                    "i": idx,
                    "x": x,
                    "sigma": sigma,
                    "sigma_hat": sigma,
                    "denoised": denoised,
                },
            )

        n_steps = len(sigmas) - 1
        state = None
        for i in model_trange(n_steps, disable=disable):
            sigma, sigma_next = sigmas[i : i + 2]
            denoised_rest = None
            step_result = step_function(
                i,
                x,
                sigma=sigma,
                sigma_next=sigma_next,
                model=model_,
                noise_sampler=noise_sampler,
                callback=callback,
                is_flow=is_flow,
                state=state,
            )
            if isinstance(step_result, torch.Tensor):
                x, state = step_result, None
            else:
                x, state = step_result[0], step_result[1:]
            del step_result
            if denoised_rest is not None and x_rest is not None:
                sigma, sigma_next = sigma.mean(), sigma_next.mean()
                x_rest = torch.lerp(denoised_rest, x_rest, sigma_next / sigma)
        if x_rest is None:
            return x
        return torch.cat((x.flatten(1).unsqueeze(1), x_rest), dim=-1)


class BlehHyperSampler:
    DESCRIPTION = "Hyper due to using hypercomplex number systems internally. Not because it's hyper fast or hyper good, though one can hope... This sampler has low-effort support for models that use nested latents (i.e. audio/video models like MiniMax H3 and LTX). Settings in the node will apply to the video latent portion, the audio portion will use a normal non-ancestral Euler step per sigma (and won't benefit from multistep sampling like Heun)."
    RETURN_TYPES = ("SAMPLER",)
    CATEGORY = "sampling/custom_sampling/samplers"

    @classmethod
    def INPUT_TYPES(cls):
        tableau_modes = sorted(f"tableau_{tk}" for tk in TABLEAU_PRESETS)
        return {
            "required": {
                "eta": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": 0.0,
                        "max": 9999.0,
                        "tooltip": "TBD",
                    },
                ),
                "s_noise": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -9999.0,
                        "max": 9999.0,
                        "tooltip": "Scale factor on the noise. This only affects the angle, not the magnitude like normal samplers.",
                    },
                ),
                "step_dim": (
                    "INT",
                    {"default": 1, "min": -1000, "max": 1000},
                ),
                "noise_dim": (
                    "INT",
                    {"default": 1, "min": -1000, "max": 1000},
                ),
                "sampler_mode": (
                    (
                        "euler",
                        "multistep",
                        "multistep_legacy",
                        "multistep_legacy_derivative",
                        "heun",
                        *tableau_modes,
                    ),
                    {
                        "default": "multistep",
                    },
                ),
                "noise_phase": (
                    (
                        "pred",
                        "pred_scaled",
                        "derivative",
                        "image",
                        "step",
                    ),
                    {
                        "default": "pred",
                        "tooltip": "Controls what sampling phase rotor noise is added at.\n\n"
                        "pred: Uses the noise prediction side of the latent.\n"
                        "pred_scaled: Like pred but the effect is multiplied by the sigma.\n"
                        "derivative: Like pred but the effect is multiplied by the step size.\n"
                        "image: Uses the clean image side of the latent.\n"
                        "step: Uses the full latent after the sampling step. Not recommended.\n",
                    },
                ),
                "step_scale": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -9999.0,
                        "max": 9999.0,
                        "tooltip": "TBD",
                    },
                ),
                "step_blend_mode": (
                    tuple(lutils.BLENDING_MODES.keys()),
                    {"default": "lerp"},
                ),
                "noise_blend_mode": (
                    tuple(lutils.BLENDING_MODES.keys()),
                    {"default": "lerp"},
                ),
                "noise_blend": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -9999.0,
                        "max": 9999.0,
                        "tooltip": "TBD",
                    },
                ),
            },
            "optional": {
                "custom_noise_vector": (
                    "SONAR_CUSTOM_NOISE,OCS_NOISE",
                    {"tooltip": "TBD"},
                ),
                "custom_noise_angle": (
                    "SONAR_CUSTOM_NOISE,OCS_NOISE",
                    {"tooltip": "TBD"},
                ),
                "yaml_params": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": "Allows specifying additional parameters with YAML. This should be a YAML object and keys will overwrite the parameters from the node.",
                    },
                ),
            },
        }

    FUNCTION = "go"

    def go(
        self,
        *,
        eta: float,
        s_noise: float,
        step_dim: int,
        noise_dim: int,
        sampler_mode: str,
        noise_phase: str,
        step_scale: float,
        step_blend_mode: str,
        noise_blend_mode: str,
        noise_blend: float,
        yaml_params: str | None = None,
        custom_noise_vector: Callable | None = None,
        custom_noise_angle: Callable | None = None,
    ) -> tuple[KSAMPLER]:
        step_blend_mode = step_blend_mode.strip().lower()
        noise_blend_mode = noise_blend_mode.strip().lower()

        params: dict[str, Any] = {
            "eta": eta,
            "s_noise": s_noise,
            "step_dim": step_dim,
            "noise_dim": noise_dim,
            "sampler_mode": sampler_mode.strip().lower(),
            "tableau": None,
            "noise_phase": noise_phase.strip().lower(),
            "step_scale": step_scale,
            "noise_blend": noise_blend,
            "step_blend_mode": step_blend_mode,
            "noise_blend_mode": noise_blend_mode,
        }
        if yaml_params is not None:
            user_params = yaml.safe_load(yaml_params)
            if isinstance(user_params, dict):
                skip_keys = frozenset(
                    (
                        "noise_vector",
                        "noise_angle",
                        "step_blend_function",
                        "noise_blend_function",
                    ),
                )
                allow_keys = frozenset(
                    k for k in CliffordHyperSampler._fields if k not in skip_keys
                )
                params |= {k: v for k, v in user_params.items() if k in allow_keys}
            elif user_params is not None:
                raise ValueError("yaml_params must define an object if specified")

        step_blend_mode = params.pop("step_blend_mode").strip().lower()
        noise_blend_mode = params.pop("noise_blend_mode").strip().lower()
        sampler_mode = params.pop("sampler_mode").strip().lower()

        if sampler_mode.startswith("tableau_"):
            user_tableau = params.pop("tableau", None)
            tableau = (
                ButcherTableau.from_dict(user_tableau)
                if isinstance(user_tableau, dict)
                else TABLEAU_PRESETS[sampler_mode.removeprefix("tableau_")]
            )
            sampler_mode = "tableau"
        else:
            tableau = params.pop("tableau", None)
            if isinstance("tableau", dict):
                sampler_mode = "tableau"
                tableau = ButcherTableau.from_dict(tableau)
            elif tableau is not None:
                raise TypeError("Bad type for tableau")

        sampler = CliffordHyperSampler(
            sampler_mode=sampler_mode,
            tableau=tableau,
            step_blend_function=None
            if step_blend_mode == "lerp"
            else lutils.BLENDING_MODES[step_blend_mode],
            noise_blend_function=None
            if noise_blend_mode == "lerp"
            else lutils.BLENDING_MODES[noise_blend_mode],
            noise_vector=custom_noise_vector,
            noise_angle=custom_noise_angle,
            **params,
        )
        return (KSAMPLER(sampler),)
