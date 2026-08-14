"""
Load a trained checkpoint and generate samples from it.

Run:
    python generate_samples.py --checkpoint checkpoints/model_epoch5.pt
"""

import argparse
import torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

from model import SimpleCNNDenoiser, NoiseSchedule


@torch.no_grad()
def sample(model, schedule, image_shape, device, n_samples=16):
    """Full reverse process: x_T (pure noise) -> x_0 (image), one step at a time."""
    model.eval()

    x_t = torch.randn(n_samples, *image_shape, device=device)

    for t_val in reversed(range(schedule.timesteps)):
        t = torch.full((n_samples,), t_val, device=device, dtype=torch.long)

        predicted_noise = model(x_t, t)

        alpha_t = schedule.alphas[t_val]
        alpha_bar_t = schedule.alphas_cumprod[t_val]
        beta_t = schedule.betas[t_val]

        coef = beta_t / torch.sqrt(1 - alpha_bar_t)
        mean = (1 / torch.sqrt(alpha_t)) * (x_t - coef * predicted_noise)

        if t_val > 0:
            noise = torch.randn_like(x_t)
            sigma_t = torch.sqrt(beta_t)
            x_t = mean + sigma_t * noise
        else:
            x_t = mean

        # optional: progress indicator, since 1000 steps takes a while
        if t_val % 100 == 0:
            print(f"Sampling... t={t_val}")

    return x_t  # final x_0, in [-1, 1] range


def unnormalize(x):
    """[-1, 1] -> [0, 1] for saving/plotting."""
    return (x.clamp(-1, 1) + 1) / 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to a .pt checkpoint file")
    parser.add_argument("--n_samples", type=int, default=16, help="Number of images to generate")
    parser.add_argument("--timesteps", type=int, default=500, help="Must match the T used during training")
    parser.add_argument("--hidden_channels", type=int, default=64, help="Must match the model used during training")
    parser.add_argument("--output", type=str, default="generated_samples.png", help="Output image filename")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # rebuild the exact same architecture used in training, then load weights
    model = SimpleCNNDenoiser(in_channels=3, hidden_channels=args.hidden_channels, num_blocks=5).to(device)
    state_dict = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Loaded checkpoint: {args.checkpoint}")

    schedule = NoiseSchedule(timesteps=args.timesteps, device=device)

    print(f"Generating {args.n_samples} samples ({args.timesteps} steps each)...")
    samples = sample(model, schedule, image_shape=(3, 32, 32), device=device, n_samples=args.n_samples)

    samples = unnormalize(samples).cpu()

    # arrange into a grid and save as a single PNG
    grid = make_grid(samples, nrow=4, padding=2)
    grid_img = grid.permute(1, 2, 0).numpy()

    plt.figure(figsize=(8, 8))
    plt.imshow(grid_img)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(args.output, dpi=150)
    print(f"Saved samples to {args.output}")
    plt.show()


if __name__ == "__main__":
    main()