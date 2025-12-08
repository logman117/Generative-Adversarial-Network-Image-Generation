"""GAN Trainer with mixed precision support."""
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm

from .losses import (
    bce_loss_generator, bce_loss_discriminator,
    wasserstein_loss_generator, wasserstein_loss_discriminator,
    gradient_penalty
)


class GANTrainer:
    """Trainer for GAN models with support for BCE and WGAN-GP losses.

    Args:
        generator: Generator network
        discriminator: Discriminator network
        device: Device to train on (cuda/cpu)
        latent_dim: Dimension of latent noise vector
        lr_g: Learning rate for generator
        lr_d: Learning rate for discriminator
        loss_type: 'bce' or 'wgan-gp'
        lambda_gp: Gradient penalty coefficient for WGAN-GP
        n_critic: Number of D updates per G update (WGAN-GP)
        use_amp: Use automatic mixed precision (FP16)
    """

    def __init__(
        self,
        generator: nn.Module,
        discriminator: nn.Module,
        device: torch.device,
        latent_dim: int = 100,
        lr_g: float = 0.0002,
        lr_d: float = 0.0002,
        beta1: float = 0.5,
        beta2: float = 0.999,
        loss_type: str = 'bce',
        lambda_gp: float = 10.0,
        n_critic: int = 1,
        use_amp: bool = False
    ):
        self.generator = generator
        self.discriminator = discriminator
        self.device = device
        self.latent_dim = latent_dim
        self.loss_type = loss_type
        self.lambda_gp = lambda_gp
        self.n_critic = n_critic
        self.use_amp = use_amp

        # Optimizers
        if loss_type == 'wgan-gp':
            # WGAN-GP uses different betas
            self.g_optimizer = torch.optim.Adam(
                generator.parameters(), lr=lr_g, betas=(0.0, 0.9)
            )
            self.d_optimizer = torch.optim.Adam(
                discriminator.parameters(), lr=lr_d, betas=(0.0, 0.9)
            )
        else:
            self.g_optimizer = torch.optim.Adam(
                generator.parameters(), lr=lr_g, betas=(beta1, beta2)
            )
            self.d_optimizer = torch.optim.Adam(
                discriminator.parameters(), lr=lr_d, betas=(beta1, beta2)
            )

        # Mixed precision scaler
        self.scaler = GradScaler('cuda') if use_amp else None

        # Training history
        self.history: Dict[str, List[float]] = {
            'g_loss': [],
            'd_loss': [],
            'd_real': [],
            'd_fake': []
        }

        self._step = 0

    def train_discriminator_step(
        self,
        real_images: torch.Tensor
    ) -> Tuple[float, float, float]:
        """Single discriminator training step.

        Args:
            real_images: Batch of real images

        Returns:
            Tuple of (d_loss, d_real_score, d_fake_score)
        """
        batch_size = real_images.size(0)
        real_images = real_images.to(self.device)

        self.d_optimizer.zero_grad(set_to_none=True)

        # Generate fake images
        z = torch.randn(batch_size, self.latent_dim, device=self.device)

        if self.use_amp and self.device.type == 'cuda':
            with autocast(device_type='cuda', dtype=torch.float16):
                fake_images = self.generator(z).detach()
                real_scores = self.discriminator(real_images)
                fake_scores = self.discriminator(fake_images)

                if self.loss_type == 'wgan-gp':
                    d_loss = wasserstein_loss_discriminator(real_scores, fake_scores)
                    gp = gradient_penalty(
                        self.discriminator, real_images, fake_images, self.device
                    )
                    d_loss = d_loss + self.lambda_gp * gp
                else:
                    d_loss = bce_loss_discriminator(real_scores, fake_scores)

            self.scaler.scale(d_loss).backward()
            self.scaler.step(self.d_optimizer)
            self.scaler.update()
        else:
            fake_images = self.generator(z).detach()
            real_scores = self.discriminator(real_images)
            fake_scores = self.discriminator(fake_images)

            if self.loss_type == 'wgan-gp':
                d_loss = wasserstein_loss_discriminator(real_scores, fake_scores)
                gp = gradient_penalty(
                    self.discriminator, real_images, fake_images, self.device
                )
                d_loss = d_loss + self.lambda_gp * gp
            else:
                d_loss = bce_loss_discriminator(real_scores, fake_scores)

            d_loss.backward()
            self.d_optimizer.step()

        return (
            d_loss.item(),
            real_scores.mean().item(),
            fake_scores.mean().item()
        )

    def train_generator_step(self, batch_size: int) -> float:
        """Single generator training step.

        Args:
            batch_size: Number of samples to generate

        Returns:
            Generator loss value
        """
        self.g_optimizer.zero_grad(set_to_none=True)

        z = torch.randn(batch_size, self.latent_dim, device=self.device)

        if self.use_amp and self.device.type == 'cuda':
            with autocast(device_type='cuda', dtype=torch.float16):
                fake_images = self.generator(z)
                fake_scores = self.discriminator(fake_images)

                if self.loss_type == 'wgan-gp':
                    g_loss = wasserstein_loss_generator(fake_scores)
                else:
                    g_loss = bce_loss_generator(fake_scores)

            self.scaler.scale(g_loss).backward()
            self.scaler.step(self.g_optimizer)
            self.scaler.update()
        else:
            fake_images = self.generator(z)
            fake_scores = self.discriminator(fake_images)

            if self.loss_type == 'wgan-gp':
                g_loss = wasserstein_loss_generator(fake_scores)
            else:
                g_loss = bce_loss_generator(fake_scores)

            g_loss.backward()
            self.g_optimizer.step()

        return g_loss.item()

    def train_epoch(
        self,
        dataloader: torch.utils.data.DataLoader,
        verbose: bool = False
    ) -> Dict[str, List[float]]:
        """Train for one epoch.

        Args:
            dataloader: DataLoader for real images
            verbose: Show progress bar

        Returns:
            Dictionary with losses for this epoch
        """
        self.generator.train()
        self.discriminator.train()

        epoch_losses = {'g_loss': [], 'd_loss': []}

        iterator = tqdm(dataloader, desc='Training') if verbose else dataloader

        for batch in iterator:
            # Handle both (images, labels) and (images,) formats
            if isinstance(batch, (list, tuple)):
                real_images = batch[0]
            else:
                real_images = batch

            batch_size = real_images.size(0)

            # Train discriminator (possibly multiple times for WGAN-GP)
            for _ in range(self.n_critic):
                d_loss, d_real, d_fake = self.train_discriminator_step(real_images)

            # Train generator
            g_loss = self.train_generator_step(batch_size)

            epoch_losses['g_loss'].append(g_loss)
            epoch_losses['d_loss'].append(d_loss)

            self._step += 1

        return epoch_losses

    def train(
        self,
        dataloader: torch.utils.data.DataLoader,
        epochs: int = 100,
        verbose: bool = False,
        save_every: Optional[int] = None,
        save_path: Optional[str] = None,
        callback: Optional[callable] = None
    ) -> Dict[str, List[float]]:
        """Full training loop.

        Args:
            dataloader: DataLoader for real images
            epochs: Number of epochs to train
            verbose: Show progress
            save_every: Save checkpoint every N epochs
            save_path: Path for checkpoints
            callback: Optional callback function called each epoch

        Returns:
            Training history dictionary
        """
        for epoch in range(epochs):
            epoch_losses = self.train_epoch(dataloader, verbose=verbose)

            # Record mean losses
            self.history['g_loss'].append(sum(epoch_losses['g_loss']) / len(epoch_losses['g_loss']))
            self.history['d_loss'].append(sum(epoch_losses['d_loss']) / len(epoch_losses['d_loss']))

            if verbose:
                print(f"Epoch {epoch+1}/{epochs} - "
                      f"G Loss: {self.history['g_loss'][-1]:.4f}, "
                      f"D Loss: {self.history['d_loss'][-1]:.4f}")

            # Save checkpoint
            if save_every and save_path and (epoch + 1) % save_every == 0:
                self.save_checkpoint(f"{save_path}/checkpoint_epoch_{epoch+1}.pt")

            # Callback
            if callback:
                callback(epoch, self.history)

        return self.history

    def generate_samples(
        self,
        n_samples: int = 16,
        seed: Optional[int] = None
    ) -> torch.Tensor:
        """Generate sample images.

        Args:
            n_samples: Number of samples to generate
            seed: Random seed for reproducibility

        Returns:
            Generated images tensor
        """
        self.generator.eval()

        if seed is not None:
            torch.manual_seed(seed)

        with torch.no_grad():
            z = torch.randn(n_samples, self.latent_dim, device=self.device)
            samples = self.generator(z)

        return samples

    def get_history(self) -> Dict[str, List[float]]:
        """Get training history."""
        return self.history

    def save_checkpoint(self, path: str):
        """Save model checkpoint.

        Args:
            path: Path to save checkpoint
        """
        checkpoint = {
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'g_optimizer_state_dict': self.g_optimizer.state_dict(),
            'd_optimizer_state_dict': self.d_optimizer.state_dict(),
            'history': self.history,
            'step': self._step
        }

        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()

        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str):
        """Load model checkpoint.

        Args:
            path: Path to checkpoint file
        """
        checkpoint = torch.load(path, map_location=self.device)

        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.g_optimizer.load_state_dict(checkpoint['g_optimizer_state_dict'])
        self.d_optimizer.load_state_dict(checkpoint['d_optimizer_state_dict'])
        self.history = checkpoint.get('history', self.history)
        self._step = checkpoint.get('step', 0)

        if self.scaler is not None and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
