# src/iadiff/diffusion.py
from __future__ import annotations
from typing import Optional, Callable, Tuple
import math
import torch
from torch import Tensor
import torch.nn.functional as F


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> Tensor:
    """Linear schedule from beta_start to beta_end (inclusive)."""
    return torch.linspace(beta_start, beta_end, timesteps)


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> Tensor:
    """
    Cosine schedule as in Nichol & Dhariwal (improved DDPM). Produces betas in (0,1).
    Implementation adapted to produce an array of length `timesteps`.
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps) / timesteps
    alphas_cumprod = torch.cos(((x + s) / (1 + s)) * math.pi / 2) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.999)


class GaussianDiffusion:
    """
    Lightweight DDPM utilities.
    - stores precomputed schedules/terms
    - provides q_sample (add noise), p_losses (training loss), and sampling loop

    model: a network that predicts noise given (noisy_x, timesteps) -> same shape as x
    """

    def __init__(
        self,
        timesteps: int = 1000,
        beta_schedule: str = "linear",
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: Optional[torch.device] = None,
    ):
        self.timesteps = timesteps
        self.device = device if device is not None else torch.device("cpu")
        if beta_schedule == "linear":
            betas = linear_beta_schedule(timesteps, beta_start, beta_end)
        elif beta_schedule == "cosine":
            betas = cosine_beta_schedule(timesteps)
        else:
            raise ValueError("Unknown beta_schedule: choose 'linear' or 'cosine'")

        # register schedules to device
        betas = betas.to(self.device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        # store tensors
        self.register_buffer = lambda name, val: setattr(self, name, val)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)

        # precompute useful terms
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("log_one_minus_alphas_cumprod", torch.log(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod))
        self.register_buffer("sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1))

        # posterior variance terms for p(x_{t-1} | x_t, x0)
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        # log version clipped for numerical stability
        self.register_buffer("posterior_variance", posterior_variance)
        self.register_buffer("posterior_log_variance_clipped", torch.log(torch.clamp(posterior_variance, min=1e-20)))
        posterior_mean_coef1 = betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        posterior_mean_coef2 = (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_mean_coef1", posterior_mean_coef1)
        self.register_buffer("posterior_mean_coef2", posterior_mean_coef2)

    def _extract(self, a: Tensor, t: Tensor, x_shape: Tuple[int, ...]) -> Tensor:
        """
        Extract entries from a tensor `a` for a batch of timesteps `t` and reshape
        to broadcast with `x` (B, C, D, H, W).
        """
        # a: (T,), t: (B,)
        out = a.gather(-1, t)  # shape (B,)
        return out.view(-1, *([1] * (len(x_shape) - 1)))

    def q_sample(self, x_start: Tensor, t: Tensor, noise: Optional[Tensor] = None) -> Tensor:
        """
        Diffuse the data (q(x_t | x_0)):
        x_t = sqrt_alphas_cumprod[t] * x_start + sqrt(1 - alphas_cumprod[t]) * noise
        """
        if noise is None:
            noise = torch.randn_like(x_start, device=self.device)
        sqrt_acp = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_om_acp = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        return sqrt_acp * x_start + sqrt_om_acp * noise

    def predict_eps_from_x(self, model: Callable[[Tensor, Tensor], Tensor], x_t: Tensor, t: Tensor) -> Tensor:
        """
        Given noisy x_t and timesteps t, get model's predicted noise.
        Model is expected to accept (x_t, t) where t is (B,) ints or floats.
        """
        return model(x_t, t)

    def p_losses(self, model: Callable[[Tensor, Tensor], Tensor], x_start: Tensor, t: Tensor, noise: Optional[Tensor] = None) -> Tensor:
        """
        Compute loss (MSE between true noise and predicted noise).
        This corresponds to the simplified objective in DDPM papers.
        """
        if noise is None:
            noise = torch.randn_like(x_start, device=self.device)
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        predicted_noise = self.predict_eps_from_x(model, x_noisy, t)
        loss = F.mse_loss(predicted_noise, noise, reduction="mean")
        return loss

    @torch.no_grad()
    def p_mean_variance(self, model: Callable[[Tensor, Tensor], Tensor], x_t: Tensor, t: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Given x_t and t, compute the posterior mean and variance for p(x_{t-1} | x_t).
        We use the parameterization where model predicts epsilon (noise).
        Returns (model_mean, posterior_variance, posterior_log_variance)
        """
        # predict eps
        eps_pred = model(x_t, t)
        # compute x0 estimate
        sqrt_recip_acp_t = self._extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape)
        sqrt_recipm1_acp_t = self._extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)
        x0_pred = sqrt_recip_acp_t * x_t - sqrt_recipm1_acp_t * eps_pred
        # clamp x0 into valid range [-1,1] or [0,1] depending on preprocessing; use [-1,1] safe clamp here
        x0_pred = torch.clamp(x0_pred, -1.0, 1.0)

        # posterior mean coefficients
        coef1 = self._extract(self.posterior_mean_coef1, t, x_t.shape)
        coef2 = self._extract(self.posterior_mean_coef2, t, x_t.shape)
        model_mean = coef1 * x0_pred + coef2 * x_t

        posterior_variance_t = self._extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_t = self._extract(self.posterior_log_variance_clipped, t, x_t.shape)

        return model_mean, posterior_variance_t, posterior_log_variance_t

    @torch.no_grad()
    def p_sample(self, model: Callable[[Tensor, Tensor], Tensor], x_t: Tensor, t: Tensor) -> Tensor:
        """
        Sample x_{t-1} given x_t using the model (single step).
        t is a (B,) tensor with integer timesteps in [0, T-1].
        """
        model_mean, posterior_variance, posterior_log_variance = self.p_mean_variance(model, x_t, t)

        # if t == 0 then return mean (no noise)
        nonzero_mask = (t != 0).float().view(-1, *([1] * (len(x_t.shape) - 1)))
        noise = torch.randn_like(x_t, device=self.device)
        sample = model_mean + nonzero_mask * (0.5 * posterior_log_variance).exp() * noise
        return sample

    @torch.no_grad()
    def p_sample_loop(self, model: Callable[[Tensor, Tensor], Tensor], shape: Tuple[int, int, int, int, int]) -> Tensor:
        """
        Iteratively sample from p(x_{t-1} | x_t) starting from x_T ~ N(0, I).
        shape: (B, C, D, H, W)
        Returns generated x_0 (B, C, D, H, W)
        """
        b = shape[0]
        x_t = torch.randn(shape, device=self.device)

        for t_idx in reversed(range(self.timesteps)):
            t = torch.full((b,), t_idx, device=self.device, dtype=torch.long)
            x_t = self.p_sample(model, x_t, t)
        return x_t

    @torch.no_grad()
    def sample(self, model: Callable[[Tensor, Tensor], Tensor], batch_size: int, spatial_shape: Tuple[int, int, int], channels: int = 1) -> Tensor:
        """
        Convenience wrapper to sample `batch_size` volumes of shape (channels, D, H, W).
        """
        shape = (batch_size, channels, *spatial_shape)
        return self.p_sample_loop(model, shape)
