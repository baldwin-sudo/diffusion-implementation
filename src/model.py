import math
import torch
import torch.nn as nn


# it embeds the timestamp t to a certain dimension ( bcausea scalar is not so useful) we chose sinisudal because it's continuous and lean so we can map between low noise level and high noisel evel a
class SinusoidalPositionEmbeddings(nn.Module):
    """Maps integer timesteps -> a fixed-size sinusoidal vector (no learned params)."""
 
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
 
    def forward(self, time):
        # time: shape [B], integer timesteps
        device = time.device
        half_dim = self.dim // 2
        freq_scale = math.log(10000) / (half_dim - 1)
        freqs = torch.exp(torch.arange(half_dim, device=device) * -freq_scale)
        args = time[:, None].float() * freqs[None, :]          # [B, half_dim]
        embeddings = torch.cat((args.sin(), args.cos()), dim=-1)  # [B, dim]
        return embeddings
 
# ---------------------------------------------------------------------------
# 2. A single residual conv block with timestep conditioning
# ---------------------------------------------------------------------------
class ResBlock(nn.Module):
    """
    conv -> norm -> act -> (+ time embedding) -> conv -> norm -> act -> (+ residual)
    Keeps spatial resolution constant (no down/up-sampling).
    """
 
    def __init__(self, channels, time_emb_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(8, channels)
        self.act1 = nn.SiLU()
 
        # Projects the time embedding to match the channel count so it can be added
        # to the feature map (broadcast over spatial dims).
        self.time_proj = nn.Linear(time_emb_dim, channels)
 
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, channels)
        self.act2 = nn.SiLU()
 
    def forward(self, x, t_emb):
        h = self.act1(self.norm1(self.conv1(x)))
 
        # inject timestep info: [B, C] -> [B, C, 1, 1] so it broadcasts over H, W
        t = self.time_proj(t_emb)[:, :, None, None]
        h = h + t
 
        h = self.act2(self.norm2(self.conv2(h)))
        return x + h  # residual connection
 

# ---------------------------------------------------------------------------
# 3. The full denoiser: plain stack of ResBlocks, constant resolution
# ---------------------------------------------------------------------------
class SimpleCNNDenoiser(nn.Module):
    """
    Predicts the noise epsilon added to an image, given the noisy image x_t
    and the timestep t. No downsampling / upsampling / attention.
 
    Input:  x_t  [B, C, H, W], t [B]
    Output: predicted noise, same shape as x_t
    """
 
    def __init__(self, in_channels=3, hidden_channels=64, num_blocks=3, time_emb_dim=256):
        super().__init__()
 
        # timestep embedding -> small MLP
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )
 
        self.in_conv = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1)
 
        self.blocks = nn.ModuleList([
            ResBlock(hidden_channels, time_emb_dim) for _ in range(num_blocks)
        ])
 
        self.out_norm = nn.GroupNorm(8, hidden_channels)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(hidden_channels, in_channels, kernel_size=3, padding=1)
 
    def forward(self, x, t):
        t_emb = self.time_mlp(t)          # [B, time_emb_dim]
        h = self.in_conv(x)               # [B, hidden, H, W]
 
        for block in self.blocks:
            h = block(h, t_emb)
 
        h = self.out_act(self.out_norm(h))
        return self.out_conv(h)           # [B, in_channels, H, W]

# ---------------------------------------------------------------------------
# 4. Noise schedule utilities (no network involved, pure precomputed tensors)
# ---------------------------------------------------------------------------
class NoiseSchedule:
    """Precomputes beta_t, alpha_t, and cumulative products used in the forward
    process and sampling loop."""
 
    def __init__(self, timesteps=1000, beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.timesteps = timesteps
 
        self.betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
 
        # convenience precomputations used repeatedly in forward/sampling math
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
 
    def to(self, device):
        for name in [
            "betas", "alphas", "alphas_cumprod",
            "sqrt_alphas_cumprod", "sqrt_one_minus_alphas_cumprod",
        ]:
            setattr(self, name, getattr(self, name).to(device))
        return self
 