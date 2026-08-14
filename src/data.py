"""
CIFAR-10 loading for DDPM training.

Important normalization note: diffusion models assume the data is roughly
zero-mean / unit-scale, because the forward process (x_t = sqrt(a_bar)*x_0 + ...)
is built around that assumption. So we scale pixels to [-1, 1], NOT the usual
[0, 1] used for classification tasks.
"""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def get_cifar10_dataloaders(
    data_dir="./data",
    batch_size=64,
    val_fraction=0.02,
    num_workers=4,
    seed=42,
):
    """
    Returns train_loader, val_loader.

    val_fraction is small on purpose: for generative modeling we don't need a
    big held-out set the way you would for classification accuracy. We mainly
    use validation loss as a sanity check that the model isn't overfitting to
    specific training images, not as the primary quality signal (that's what
    visual sampling / FID are for, later).
    """

    # Scale to [-1, 1]. CIFAR-10 images load as [0, 1] floats via ToTensor(),
    # so (x - 0.5) / 0.5 remaps that to [-1, 1].
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    # download=True will fetch CIFAR-10 (~170MB) into data_dir on first run.
    full_train = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform
    )

    # We deliberately ignore CIFAR-10's labels entirely — DDPM here is
    # unconditional generation, so labels are never used anywhere in training.

    n_val = int(len(full_train) * val_fraction)
    n_train = len(full_train) - n_val

    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(full_train, [n_train, n_val], generator=generator)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,  # keeps every batch the same size, simpler for the training loop
    )

    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader


if __name__ == "__main__":
    train_loader, val_loader = get_cifar10_dataloaders(batch_size=64)

    print(f"Train batches: {len(train_loader)}  ({len(train_loader.dataset)} images)")
    print(f"Val batches:   {len(val_loader)}  ({len(val_loader.dataset)} images)")

    # Pull one batch and check shape / value range
    x, _ = next(iter(train_loader))
    print("Batch shape:", x.shape)          # expect [64, 3, 32, 32]
    print("Value range:", x.min().item(), "to", x.max().item())  # expect roughly -1 to 1