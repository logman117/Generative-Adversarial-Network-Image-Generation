"""GAN training utilities."""
from .losses import bce_loss, wasserstein_loss, gradient_penalty
from .trainer import GANTrainer

__all__ = ['bce_loss', 'wasserstein_loss', 'gradient_penalty', 'GANTrainer']
