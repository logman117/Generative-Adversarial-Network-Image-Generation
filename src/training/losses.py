"""GAN loss functions: BCE, Wasserstein, Gradient Penalty."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def bce_loss_generator(fake_scores: torch.Tensor) -> torch.Tensor:
    """Binary Cross Entropy loss for generator.

    Generator wants discriminator to classify fake images as real (label=1).

    Args:
        fake_scores: Discriminator scores for generated images (logits)

    Returns:
        Generator BCE loss (scalar)
    """
    # Generator wants D(G(z)) to be classified as real (1)
    target = torch.ones_like(fake_scores)
    return F.binary_cross_entropy_with_logits(fake_scores, target)


def bce_loss_discriminator(
    real_scores: torch.Tensor,
    fake_scores: torch.Tensor
) -> torch.Tensor:
    """Binary Cross Entropy loss for discriminator.

    Discriminator wants to:
    - Classify real images as real (label=1)
    - Classify fake images as fake (label=0)

    Args:
        real_scores: Discriminator scores for real images (logits)
        fake_scores: Discriminator scores for fake images (logits)

    Returns:
        Discriminator BCE loss (scalar)
    """
    real_target = torch.ones_like(real_scores)
    fake_target = torch.zeros_like(fake_scores)

    real_loss = F.binary_cross_entropy_with_logits(real_scores, real_target)
    fake_loss = F.binary_cross_entropy_with_logits(fake_scores, fake_target)

    return real_loss + fake_loss


def wasserstein_loss_generator(fake_scores: torch.Tensor) -> torch.Tensor:
    """Wasserstein loss for generator.

    Generator wants to maximize D(G(z)), so minimize -D(G(z)).

    Args:
        fake_scores: Critic scores for generated images

    Returns:
        Generator Wasserstein loss (scalar)
    """
    return -fake_scores.mean()


def wasserstein_loss_discriminator(
    real_scores: torch.Tensor,
    fake_scores: torch.Tensor
) -> torch.Tensor:
    """Wasserstein loss for discriminator (critic).

    Critic wants to maximize E[D(real)] - E[D(fake)].
    So we minimize -(E[D(real)] - E[D(fake)]) = E[D(fake)] - E[D(real)].

    Args:
        real_scores: Critic scores for real images
        fake_scores: Critic scores for fake images

    Returns:
        Discriminator Wasserstein loss (scalar)
    """
    return fake_scores.mean() - real_scores.mean()


def gradient_penalty(
    discriminator: nn.Module,
    real_images: torch.Tensor,
    fake_images: torch.Tensor,
    device: torch.device,
    lambda_gp: float = 1.0
) -> torch.Tensor:
    """Compute gradient penalty for WGAN-GP.

    Enforces 1-Lipschitz constraint by penalizing gradients that deviate from 1.

    Args:
        discriminator: Discriminator/Critic network
        real_images: Batch of real images
        fake_images: Batch of fake/generated images
        device: Device to compute on
        lambda_gp: Gradient penalty coefficient (default 1.0, typically 10.0 in training)

    Returns:
        Gradient penalty (scalar)
    """
    batch_size = real_images.size(0)

    # Random interpolation coefficient
    alpha = torch.rand(batch_size, 1, 1, 1, device=device)

    # Interpolate between real and fake images
    interpolated = alpha * real_images + (1 - alpha) * fake_images
    interpolated.requires_grad_(True)

    # Forward pass through discriminator
    d_interpolated = discriminator(interpolated)

    # Compute gradients
    gradients = torch.autograd.grad(
        outputs=d_interpolated,
        inputs=interpolated,
        grad_outputs=torch.ones_like(d_interpolated),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    # Flatten gradients and compute norm
    gradients = gradients.view(batch_size, -1)
    gradient_norm = gradients.norm(2, dim=1)

    # Penalty: (||grad|| - 1)^2
    penalty = ((gradient_norm - 1) ** 2).mean()

    return penalty


# Aliases for simpler import
bce_loss = {
    'generator': bce_loss_generator,
    'discriminator': bce_loss_discriminator
}

wasserstein_loss = {
    'generator': wasserstein_loss_generator,
    'discriminator': wasserstein_loss_discriminator
}
