"""
Visualize the forward diffusion process: take one real image, apply the
closed-form noising formula at several timesteps, and plot them side by side.

This is a good sanity check before writing the training loop: if this looks
wrong (e.g. it doesn't smoothly go from clean -> static, or it becomes pure
noise too early/late), your NoiseSchedule or forward formula has a bug.
"""

import torch
import matplotlib.pyplot as plt

from model import NoiseSchedule
from data import get_cifar10_dataloaders


def forward_diffusion_sample(x_0, t, schedule):
    """
    Implements: x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise

    x_0: clean image(s), shape [B, C, H, W]
    t:   timestep(s), shape [B]
    """
    noise = torch.randn_like(x_0)

    # index into precomputed schedule tensors, then reshape to broadcast
    # over channel/height/width: [B] -> [B, 1, 1, 1]
    sqrt_alphas_cumprod_t = schedule.sqrt_alphas_cumprod[t][:, None, None, None]
    sqrt_one_minus_alphas_cumprod_t = schedule.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]

    x_t = sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise
    return x_t


def unnormalize(x):
    """[-1, 1] -> [0, 1] for plotting."""
    return (x.clamp(-1, 1) + 1) / 2


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    schedule = NoiseSchedule(timesteps=1000, device=device)

    train_loader, _ = get_cifar10_dataloaders(batch_size=1)
    x_0, _ = next(iter(train_loader))
    x_0 = x_0.to(device)  # shape [1, 3, 32, 32]

    # timesteps to visualize: 0, 100, 200, ..., 900 (10 panels)
    timesteps_to_show = list(range(0, 1000, 100))

    fig, axes = plt.subplots(1, len(timesteps_to_show), figsize=(2 * len(timesteps_to_show), 2.5))

    for ax, t_val in zip(axes, timesteps_to_show):
        t = torch.tensor([t_val], device=device)
        x_t = forward_diffusion_sample(x_0, t, schedule)

        img = unnormalize(x_t[0]).permute(1, 2, 0).cpu().numpy()  # CHW -> HWC
        ax.imshow(img)
        ax.set_title(f"t={t_val}")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("forward_process_visualization.png", dpi=150)
    print("Saved forward_process_visualization.png")
    plt.show()


if __name__ == "__main__":
    main()