"""Tests for GAN loss functions - TDD."""
import pytest
import torch
import torch.nn as nn
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.training.losses import (
    bce_loss_generator, bce_loss_discriminator,
    wasserstein_loss_generator, wasserstein_loss_discriminator,
    gradient_penalty
)


class TestBCELoss:
    """Test Binary Cross Entropy loss functions."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def test_bce_generator_loss_real_label(self, device):
        """Test generator BCE loss with real labels."""
        fake_scores = torch.randn(16, 1, device=device)
        loss = bce_loss_generator(fake_scores)
        assert loss.shape == ()  # Scalar
        assert not torch.isnan(loss)
        assert loss > 0  # BCE loss is always positive

    def test_bce_discriminator_loss(self, device):
        """Test discriminator BCE loss."""
        real_scores = torch.randn(16, 1, device=device) + 1  # Slightly positive
        fake_scores = torch.randn(16, 1, device=device) - 1  # Slightly negative
        loss = bce_loss_discriminator(real_scores, fake_scores)
        assert loss.shape == ()
        assert not torch.isnan(loss)
        assert loss > 0

    def test_bce_loss_gradient_flow(self, device):
        """Test gradients flow through BCE loss."""
        scores = torch.randn(16, 1, device=device, requires_grad=True)
        loss = bce_loss_generator(scores)
        loss.backward()
        assert scores.grad is not None

    def test_bce_perfect_discriminator_high_loss_for_generator(self, device):
        """Test when D perfectly classifies fakes, G loss is high."""
        # Very negative scores = D thinks these are fake
        fake_scores = torch.full((16, 1), -10.0, device=device)
        loss = bce_loss_generator(fake_scores)
        assert loss > 5.0  # High loss when D says "fake"

    def test_bce_fooled_discriminator_low_loss_for_generator(self, device):
        """Test when D is fooled, G loss is low."""
        # Very positive scores = D thinks these are real
        fake_scores = torch.full((16, 1), 10.0, device=device)
        loss = bce_loss_generator(fake_scores)
        assert loss < 0.1  # Low loss when D says "real"


class TestWassersteinLoss:
    """Test Wasserstein (WGAN) loss functions."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def test_wasserstein_generator_loss(self, device):
        """Test WGAN generator loss (wants to maximize fake scores)."""
        fake_scores = torch.randn(16, 1, device=device)
        loss = wasserstein_loss_generator(fake_scores)
        assert loss.shape == ()
        assert not torch.isnan(loss)

    def test_wasserstein_discriminator_loss(self, device):
        """Test WGAN discriminator loss."""
        real_scores = torch.randn(16, 1, device=device) + 1
        fake_scores = torch.randn(16, 1, device=device) - 1
        loss = wasserstein_loss_discriminator(real_scores, fake_scores)
        assert loss.shape == ()
        assert not torch.isnan(loss)

    def test_wasserstein_loss_is_negative_critic_difference(self, device):
        """Test WGAN-D loss = -(E[D(real)] - E[D(fake)])."""
        real_scores = torch.full((16, 1), 5.0, device=device)
        fake_scores = torch.full((16, 1), -5.0, device=device)
        loss = wasserstein_loss_discriminator(real_scores, fake_scores)
        # D wants to maximize real - fake, so loss = -(real - fake) = fake - real
        expected = fake_scores.mean() - real_scores.mean()
        assert torch.isclose(loss, expected)

    def test_wasserstein_gradient_flow(self, device):
        """Test gradients flow through Wasserstein loss."""
        scores = torch.randn(16, 1, device=device, requires_grad=True)
        loss = wasserstein_loss_generator(scores)
        loss.backward()
        assert scores.grad is not None


class TestGradientPenalty:
    """Test gradient penalty for WGAN-GP."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @pytest.fixture
    def discriminator(self, device):
        from src.models.discriminator import Discriminator
        return Discriminator(img_channels=1, img_size=28).to(device)

    def test_gradient_penalty_shape(self, discriminator, device):
        """Test gradient penalty returns scalar."""
        real = torch.randn(8, 1, 28, 28, device=device)
        fake = torch.randn(8, 1, 28, 28, device=device)
        gp = gradient_penalty(discriminator, real, fake, device)
        assert gp.shape == ()

    def test_gradient_penalty_non_negative(self, discriminator, device):
        """Test gradient penalty is non-negative."""
        real = torch.randn(8, 1, 28, 28, device=device)
        fake = torch.randn(8, 1, 28, 28, device=device)
        gp = gradient_penalty(discriminator, real, fake, device)
        assert gp >= 0

    def test_gradient_penalty_finite(self, discriminator, device):
        """Test gradient penalty is finite."""
        real = torch.randn(8, 1, 28, 28, device=device)
        fake = torch.randn(8, 1, 28, 28, device=device)
        gp = gradient_penalty(discriminator, real, fake, device)
        assert not torch.isnan(gp)
        assert not torch.isinf(gp)

    def test_gradient_penalty_gradient_flow(self, discriminator, device):
        """Test gradients flow through gradient penalty."""
        real = torch.randn(8, 1, 28, 28, device=device)
        fake = torch.randn(8, 1, 28, 28, device=device)
        gp = gradient_penalty(discriminator, real, fake, device)
        gp.backward()
        # Check discriminator got gradients
        has_grad = any(p.grad is not None for p in discriminator.parameters())
        assert has_grad

    def test_gradient_penalty_interpolation(self, discriminator, device):
        """Test GP uses interpolation between real and fake."""
        # If real == fake, GP should still work
        images = torch.randn(8, 1, 28, 28, device=device)
        gp = gradient_penalty(discriminator, images, images.clone(), device)
        assert not torch.isnan(gp)

    def test_gradient_penalty_different_batch_sizes(self, discriminator, device):
        """Test GP works with different batch sizes."""
        for bs in [4, 8, 16]:
            real = torch.randn(bs, 1, 28, 28, device=device)
            fake = torch.randn(bs, 1, 28, 28, device=device)
            gp = gradient_penalty(discriminator, real, fake, device)
            assert gp.shape == ()


class TestLossIntegration:
    """Test losses work together in training scenario."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def test_full_wgan_gp_step(self, device):
        """Test complete WGAN-GP loss computation."""
        from src.models.generator import Generator
        from src.models.discriminator import Discriminator

        gen = Generator(latent_dim=100, img_channels=1, img_size=28).to(device)
        disc = Discriminator(img_channels=1, img_size=28).to(device)

        # Real images
        real = torch.randn(8, 1, 28, 28, device=device)

        # Fake images
        z = torch.randn(8, 100, device=device)
        fake = gen(z).detach()

        # Discriminator scores
        real_scores = disc(real)
        fake_scores = disc(fake)

        # WGAN-GP loss
        d_loss = wasserstein_loss_discriminator(real_scores, fake_scores)
        gp = gradient_penalty(disc, real, fake, device)
        total_d_loss = d_loss + 10.0 * gp

        assert not torch.isnan(total_d_loss)
        assert total_d_loss.requires_grad
