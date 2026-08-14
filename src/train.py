"""
DDPM training loop for CIFAR-10, using SimpleCNNDenoiser (no U-Net).

Run:
    python train.py
"""

import os
import torch
import torch.nn.functional as F
from torch.optim import Adam

from model import SimpleCNNDenoiser, NoiseSchedule
from data import get_cifar10_dataloaders


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TIMESTEPS = 500
BATCH_SIZE = 16          # lowered for 4GB VRAM (T1200 laptop GPU)
EPOCHS = 50
LR = 2e-4
CHECKPOINT_DIR = "checkpoints"
SAMPLE_EVERY_N_EPOCHS = 5
HIDDEN_CHANNELS = 64      # lowered from 128 for 4GB VRAM
USE_AMP = True            # mixed precision — important at this VRAM budget


# ---------------------------------------------------------------------------
# Forward process: jump straight from x_0 to x_t (closed form)
# ---------------------------------------------------------------------------
def forward_diffusion_sample(x_0, t, schedule, noise=None):
    if noise is None:
        noise = torch.randn_like(x_0)

    sqrt_alphas_cumprod_t = schedule.sqrt_alphas_cumprod[t][:, None, None, None]
    sqrt_one_minus_alphas_cumprod_t = schedule.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]

    x_t = sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise
    return x_t, noise


# ---------------------------------------------------------------------------
# One training step: sample t, noise, compute loss
# ---------------------------------------------------------------------------
def compute_loss(model, x_0, schedule, device):
    batch_size = x_0.shape[0]

    # random timestep per example in the batch
    t = torch.randint(0, schedule.timesteps, (batch_size,), device=device).long()

    x_t, noise = forward_diffusion_sample(x_0, t, schedule)
    predicted_noise = model(x_t, t)

    return F.mse_loss(predicted_noise, noise)


# ---------------------------------------------------------------------------
# Validation: same loss, no gradient updates
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, val_loader, schedule, device):
    model.eval()
    total_loss = 0.0
    n_batches = 0

    for x_0, _ in val_loader:
        x_0 = x_0.to(device)
        loss = compute_loss(model, x_0, schedule, device)
        total_loss += loss.item()
        n_batches += 1

    model.train()
    return total_loss / max(n_batches, 1)


# ---------------------------------------------------------------------------
# Sampling: full reverse process, x_T (noise) -> x_0 (image)
# ---------------------------------------------------------------------------
@torch.no_grad()
def sample(model, schedule, image_shape, device, n_samples=16):
    model.eval()

    x_t = torch.randn(n_samples, *image_shape, device=device)

    for t_val in reversed(range(schedule.timesteps)):
        t = torch.full((n_samples,), t_val, device=device, dtype=torch.long)

        predicted_noise = model(x_t, t)

        alpha_t = schedule.alphas[t_val]
        alpha_bar_t = schedule.alphas_cumprod[t_val]
        beta_t = schedule.betas[t_val]

        # mean of the reverse distribution
        coef = beta_t / torch.sqrt(1 - alpha_bar_t)
        mean = (1 / torch.sqrt(alpha_t)) * (x_t - coef * predicted_noise)

        if t_val > 0:
            noise = torch.randn_like(x_t)
            sigma_t = torch.sqrt(beta_t)
            x_t = mean + sigma_t * noise
        else:
            x_t = mean  # no noise added on the final step

    model.train()
    return x_t  # final x_0, still in [-1, 1] range


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------
def main():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    print(f"Using device: {DEVICE}")

    train_loader, val_loader = get_cifar10_dataloaders(batch_size=BATCH_SIZE)
    schedule = NoiseSchedule(timesteps=TIMESTEPS, device=DEVICE)
    model = SimpleCNNDenoiser(in_channels=3, hidden_channels=HIDDEN_CHANNELS, num_blocks=5).to(DEVICE)
    optimizer = Adam(model.parameters(), lr=LR)

    # mixed precision: roughly halves activation memory, important at 4GB VRAM
    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0

        for step, (x_0, _) in enumerate(train_loader):
            x_0 = x_0.to(DEVICE)

            optimizer.zero_grad()

            with torch.cuda.amp.autocast(enabled=USE_AMP):
                loss = compute_loss(model, x_0, schedule, DEVICE)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

            if step % 100 == 0:
                print(f"Epoch {epoch} | Step {step}/{len(train_loader)} | Loss: {loss.item():.4f}")

        avg_train_loss = running_loss / len(train_loader)
        val_loss = evaluate(model, val_loader, schedule, DEVICE)
        print(f"== Epoch {epoch} done | Train loss: {avg_train_loss:.4f} | Val loss: {val_loss:.4f} ==")

        # periodically save a checkpoint and a batch of samples
        if epoch % SAMPLE_EVERY_N_EPOCHS == 0 or epoch == EPOCHS:
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"model_epoch{epoch}.pt")
            torch.save(model.state_dict(), ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}")

            samples = sample(model, schedule, image_shape=(3, 32, 32), device=DEVICE, n_samples=16)
            torch.save(samples, os.path.join(CHECKPOINT_DIR, f"samples_epoch{epoch}.pt"))
            print(f"Saved sample batch for epoch {epoch}")


if __name__ == "__main__":
    main()