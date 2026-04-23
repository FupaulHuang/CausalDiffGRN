"""
diffusion.py

Score-based / DDPM diffusion module for gene regulatory network
adjacency matrix generation.

The denoising network ε_θ takes:
  - A noisy adjacency A_t  (N×N flattened edge features)
  - GCT gene embeddings H  (N×d) via cross-attention
  - Diffusion timestep t   (sinusoidal embedding)

and predicts the noise ε added at step t.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Noise schedule ────────────────────────────────────────────────────────────

def cosine_beta_schedule(T: int, s: float = 0.008) -> torch.Tensor:
    """
    Cosine noise schedule (Nichol & Dhariwal, 2021).
    Returns β_t values for t = 1..T.
    """
    steps = T + 1
    x = torch.linspace(0, T, steps)
    alphas_cumprod = torch.cos(((x / T) + s) / (1 + s) * math.pi / 2) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 0.0001, 0.9999)


def linear_beta_schedule(T: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    """Linear noise schedule."""
    return torch.linspace(beta_start, beta_end, T)


# ── Sinusoidal timestep embedding ─────────────────────────────────────────────

class SinusoidalTimeEmbedding(nn.Module):
    """Encodes diffusion timestep t as a sinusoidal embedding."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.proj = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: (B,) integer timestep indices or (,) scalar.
        Returns:
            (B, dim) or (dim,) embedding.
        """
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device) / (half - 1)
        )
        emb = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        return self.proj(emb)


# ── Denoising network ─────────────────────────────────────────────────────────

class DenoisingNetwork(nn.Module):
    """
    MLP-based denoising network with cross-attention conditioning on
    gene embeddings H.

    Inputs:
        a_t:  (N*N,) or (E,) flattened noisy adjacency / edge features
        H:    (N, d_gene) GCT gene embedding matrix
        t:    scalar or (1,) timestep

    Output:
        eps_pred: same shape as a_t — predicted noise
    """

    def __init__(
        self,
        num_genes: int,
        gene_emb_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_cross_attn_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_genes = num_genes
        edge_dim = num_genes * num_genes   # full adjacency

        self.time_emb = SinusoidalTimeEmbedding(hidden_dim)

        # Project noisy adjacency to hidden_dim
        self.adj_proj = nn.Linear(edge_dim, hidden_dim)

        # Cross-attention: adjacency-space query, gene-embedding key/value
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_cross_attn_heads,
            kdim=gene_emb_dim,
            vdim=gene_emb_dim,
            dropout=dropout,
            batch_first=True,
        )

        # MLP backbone
        layers = []
        for _ in range(num_layers):
            layers += [
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
            ]
        self.mlp = nn.Sequential(*layers)

        # Output projection back to edge space
        self.out_proj = nn.Linear(hidden_dim, edge_dim)

    def forward(
        self,
        a_t: torch.Tensor,     # (N*N,) or (1, N*N)
        H: torch.Tensor,       # (N, gene_emb_dim)
        t: torch.Tensor,       # scalar or (1,)
    ) -> torch.Tensor:
        """Returns predicted noise, same shape as a_t."""
        # Ensure batch dimensions
        if a_t.dim() == 1:
            a_t = a_t.unsqueeze(0)     # (1, N*N)
        if t.dim() == 0:
            t = t.unsqueeze(0)         # (1,)

        h = self.adj_proj(a_t)         # (1, hidden_dim)
        h = h + self.time_emb(t)       # add time conditioning

        # Cross-attention with gene embeddings
        H_batch = H.unsqueeze(0)       # (1, N, gene_emb_dim)
        h_q = h.unsqueeze(1)           # (1, 1, hidden_dim) as query
        h_attn, _ = self.cross_attn(h_q, H_batch, H_batch)
        h = h + h_attn.squeeze(1)      # (1, hidden_dim)

        h = self.mlp(h)
        eps = self.out_proj(h)         # (1, N*N)
        return eps.squeeze(0)          # (N*N,)


# ── DDPM diffusion wrapper ────────────────────────────────────────────────────

class GRNDiffusion(nn.Module):
    """
    DDPM wrapper for GRN adjacency matrix generation.

    Handles the forward (noising) process, the reverse (denoising) process,
    and the denoising score matching training objective.
    """

    def __init__(
        self,
        num_genes: int,
        gene_emb_dim: int = 256,
        T: int = 1000,
        noise_schedule: str = "cosine",
        hidden_dim: int = 512,
        num_layers: int = 4,
        cross_attention_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_genes = num_genes
        self.T = T

        # Pre-compute noise schedule
        if noise_schedule == "cosine":
            betas = cosine_beta_schedule(T)
        else:
            betas = linear_beta_schedule(T)

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", alphas_cumprod.sqrt())
        self.register_buffer("sqrt_one_minus_alphas_cumprod", (1 - alphas_cumprod).sqrt())
        self.register_buffer("posterior_variance",
            betas * (1 - alphas_cumprod_prev) / (1 - alphas_cumprod))

        self.denoiser = DenoisingNetwork(
            num_genes=num_genes,
            gene_emb_dim=gene_emb_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_cross_attn_heads=cross_attention_heads,
            dropout=dropout,
        )

    def q_sample(
        self,
        a0: torch.Tensor,      # (N*N,) clean adjacency
        t: torch.Tensor,       # (1,) timestep
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward diffusion: sample A_t given A_0 and timestep t.
        Returns (a_t, noise).
        """
        if noise is None:
            noise = torch.randn_like(a0)
        sqrt_alpha = self.sqrt_alphas_cumprod[t]
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t]
        a_t = sqrt_alpha * a0 + sqrt_one_minus * noise
        return a_t, noise

    def p_losses(
        self,
        a0: torch.Tensor,   # (N*N,) true adjacency (flattened)
        H: torch.Tensor,    # (N, gene_emb_dim) GCT embeddings
    ) -> torch.Tensor:
        """
        Compute denoising score matching loss for one training step.
        Samples a random t, computes A_t, and returns MSE on noise prediction.
        """
        t = torch.randint(0, self.T, (1,), device=a0.device)
        a_t, noise = self.q_sample(a0, t)
        eps_pred = self.denoiser(a_t, H, t)
        return F.mse_loss(eps_pred, noise)

    @torch.no_grad()
    def sample(
        self,
        H: torch.Tensor,    # (N, gene_emb_dim) GCT embeddings
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """
        Run the full reverse diffusion chain to sample a GRN adjacency matrix.
        Returns a0_pred of shape (N, N).
        """
        if device is None:
            device = H.device

        N2 = self.num_genes ** 2
        a_t = torch.randn(N2, device=device)

        for t_int in reversed(range(self.T)):
            t = torch.tensor([t_int], device=device)
            eps_pred = self.denoiser(a_t, H, t)

            beta_t = self.betas[t_int]
            sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t_int]
            sqrt_recip_alpha = (1.0 / (1.0 - beta_t).sqrt())

            # DDPM posterior mean
            mean = sqrt_recip_alpha * (a_t - beta_t / sqrt_one_minus * eps_pred)

            if t_int > 0:
                noise = torch.randn_like(a_t)
                a_t = mean + self.posterior_variance[t_int].sqrt() * noise
            else:
                a_t = mean

        return a_t.view(self.num_genes, self.num_genes)
