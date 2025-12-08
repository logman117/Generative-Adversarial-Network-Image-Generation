"""Visualization utilities for GAN outputs."""
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import torch
import matplotlib.pyplot as plt
import numpy as np
from typing import Optional, List
import math


def save_image_grid(
    images: torch.Tensor,
    path: str,
    nrow: int = None,
    normalize: bool = True,
    title: str = None
):
    """Save a grid of images to file.

    Args:
        images: Tensor of images (N, C, H, W)
        path: Output file path
        nrow: Number of images per row (default: sqrt(N))
        normalize: Whether to normalize images from [-1,1] to [0,1]
        title: Optional title for the plot
    """
    n_images = len(images)

    if nrow is None:
        nrow = int(math.ceil(math.sqrt(n_images)))

    ncol = int(math.ceil(n_images / nrow))

    # Move to CPU and numpy
    images = images.detach().cpu()

    if normalize:
        images = (images + 1) / 2  # [-1, 1] -> [0, 1]

    images = images.clamp(0, 1)

    fig, axes = plt.subplots(ncol, nrow, figsize=(nrow * 2, ncol * 2))

    # Handle single image case
    if n_images == 1:
        axes = np.array([[axes]])
    elif ncol == 1:
        axes = axes.reshape(1, -1)
    elif nrow == 1:
        axes = axes.reshape(-1, 1)

    for idx in range(n_images):
        row = idx // nrow
        col = idx % nrow

        img = images[idx]

        # Handle grayscale vs RGB
        if img.shape[0] == 1:
            img = img.squeeze(0)
            axes[row, col].imshow(img.numpy(), cmap='gray')
        else:
            img = img.permute(1, 2, 0).numpy()
            axes[row, col].imshow(img)

        axes[row, col].axis('off')

    # Hide empty subplots
    for idx in range(n_images, nrow * ncol):
        row = idx // nrow
        col = idx % nrow
        axes[row, col].axis('off')

    if title:
        fig.suptitle(title)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_training_curves(
    g_losses: List[float],
    d_losses: List[float],
    path: str,
    title: str = "GAN Training Curves"
):
    """Plot training loss curves.

    Args:
        g_losses: Generator losses per epoch
        d_losses: Discriminator losses per epoch
        path: Output file path
        title: Plot title
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    epochs = range(1, len(g_losses) + 1)

    # Generator loss
    ax1.plot(epochs, g_losses, 'b-', label='Generator')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Generator Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Discriminator loss
    ax2.plot(epochs, d_losses, 'r-', label='Discriminator')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.set_title('Discriminator Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()


def interpolate_latent(
    generator: torch.nn.Module,
    z1: torch.Tensor,
    z2: torch.Tensor,
    n_steps: int = 10
) -> torch.Tensor:
    """Interpolate between two latent vectors and generate images.

    Args:
        generator: Generator network
        z1: Starting latent vector (1, latent_dim)
        z2: Ending latent vector (1, latent_dim)
        n_steps: Number of interpolation steps

    Returns:
        Tensor of interpolated images (n_steps, C, H, W)
    """
    generator.eval()
    device = next(generator.parameters()).device

    z1 = z1.to(device)
    z2 = z2.to(device)

    # Linear interpolation
    alphas = torch.linspace(0, 1, n_steps, device=device)

    images = []
    with torch.no_grad():
        for alpha in alphas:
            z = (1 - alpha) * z1 + alpha * z2
            img = generator(z)
            images.append(img)

    return torch.cat(images, dim=0)


def plot_latent_interpolation(
    generator: torch.nn.Module,
    latent_dim: int,
    n_rows: int = 5,
    n_cols: int = 10,
    path: str = None,
    device: torch.device = None,
    seed: int = None
):
    """Create a grid showing latent space interpolations.

    Each row shows interpolation between two random latent vectors.

    Args:
        generator: Generator network
        latent_dim: Dimension of latent space
        n_rows: Number of interpolation rows
        n_cols: Number of interpolation steps per row
        path: Output file path
        device: Device to use
        seed: Random seed for reproducibility
    """
    if device is None:
        device = next(generator.parameters()).device

    if seed is not None:
        torch.manual_seed(seed)

    generator.eval()

    all_images = []

    with torch.no_grad():
        for _ in range(n_rows):
            z1 = torch.randn(1, latent_dim, device=device)
            z2 = torch.randn(1, latent_dim, device=device)
            row_images = interpolate_latent(generator, z1, z2, n_steps=n_cols)
            all_images.append(row_images)

    all_images = torch.cat(all_images, dim=0)

    if path:
        save_image_grid(all_images, path, nrow=n_cols, title='Latent Space Interpolation')

    return all_images
