import math
from collections.abc import Callable
from typing import Any

import torch

from ..utils import pass_kwargs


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
