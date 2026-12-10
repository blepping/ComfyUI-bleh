from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

import torch

from ..tensor_manipulation.util import normalize, normalize_std_mean

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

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
