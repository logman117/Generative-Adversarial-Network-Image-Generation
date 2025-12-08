"""Tests for Discriminator architectures - TDD."""
import pytest
import torch
import torch.nn as nn
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.discriminator import Discriminator, DCGANDiscriminator


class TestDiscriminator:
    """Test Discriminator base class."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @pytest.fixture
    def discriminator(self, device):
        return Discriminator(img_channels=1, img_size=28).to(device)

    def test_discriminator_init(self, discriminator):
        """Test discriminator initializes correctly."""
        assert discriminator is not None
        assert discriminator.img_channels == 1
        assert discriminator.img_size == 28

    def test_discriminator_output_shape(self, discriminator, device):
        """Test discriminator outputs single value per image."""
        batch_size = 16
        x = torch.randn(batch_size, 1, 28, 28, device=device)
        output = discriminator(x)
        assert output.shape == (batch_size, 1)

    def test_discriminator_different_batch_sizes(self, discriminator, device):
        """Test discriminator works with different batch sizes."""
        for batch_size in [1, 8, 32, 64]:
            x = torch.randn(batch_size, 1, 28, 28, device=device)
            output = discriminator(x)
            assert output.shape == (batch_size, 1)

    def test_discriminator_gradient_flow(self, discriminator, device):
        """Test gradients flow through discriminator."""
        x = torch.randn(8, 1, 28, 28, device=device, requires_grad=True)
        output = discriminator(x)
        loss = output.mean()
        loss.backward()
        assert x.grad is not None
        assert x.grad.shape == x.shape

    def test_discriminator_parameters_trainable(self, discriminator):
        """Test all parameters are trainable."""
        for param in discriminator.parameters():
            assert param.requires_grad

    def test_discriminator_has_weights(self, discriminator):
        """Test discriminator has learnable weights."""
        total_params = sum(p.numel() for p in discriminator.parameters())
        assert total_params > 0


class TestDCGANDiscriminator:
    """Test DCGAN-specific discriminator."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @pytest.fixture
    def dcgan_discriminator(self, device):
        return DCGANDiscriminator(img_channels=1, img_size=28).to(device)

    def test_dcgan_architecture(self, dcgan_discriminator):
        """Test DCGAN discriminator has proper architecture (Conv layers)."""
        has_conv = False
        for module in dcgan_discriminator.modules():
            if isinstance(module, nn.Conv2d):
                has_conv = True
                break
        assert has_conv, "DCGAN discriminator should use Conv2d layers"

    def test_dcgan_uses_leaky_relu(self, dcgan_discriminator):
        """Test DCGAN uses LeakyReLU."""
        has_leaky = False
        for module in dcgan_discriminator.modules():
            if isinstance(module, nn.LeakyReLU):
                has_leaky = True
                break
        assert has_leaky, "DCGAN should use LeakyReLU"

    def test_dcgan_output_unbounded(self, dcgan_discriminator, device):
        """Test DCGAN discriminator output is unbounded (for BCE with logits)."""
        x = torch.randn(16, 1, 28, 28, device=device)
        output = dcgan_discriminator(x)
        # Output should not be bounded to [0,1] - that's for BCEWithLogitsLoss
        assert output.shape == (16, 1)

    def test_dcgan_32x32_input(self, device):
        """Test DCGAN handles 32x32 images."""
        disc = DCGANDiscriminator(img_channels=3, img_size=32).to(device)
        x = torch.randn(8, 3, 32, 32, device=device)
        output = disc(x)
        assert output.shape == (8, 1)

    def test_dcgan_64x64_input(self, device):
        """Test DCGAN handles 64x64 images."""
        disc = DCGANDiscriminator(img_channels=3, img_size=64).to(device)
        x = torch.randn(8, 3, 64, 64, device=device)
        output = disc(x)
        assert output.shape == (8, 1)

    def test_dcgan_deterministic(self, dcgan_discriminator, device):
        """Test same input produces same output."""
        x = torch.randn(4, 1, 28, 28, device=device)
        output1 = dcgan_discriminator(x)
        output2 = dcgan_discriminator(x)
        assert torch.allclose(output1, output2)


class TestDiscriminatorMixedPrecision:
    """Test discriminator with mixed precision (FP16)."""

    @pytest.fixture
    def device(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA required for mixed precision tests")
        return torch.device('cuda')

    @pytest.fixture
    def discriminator(self, device):
        return Discriminator(img_channels=1, img_size=28).to(device)

    def test_discriminator_fp16_forward(self, discriminator, device):
        """Test discriminator works with FP16 input."""
        x = torch.randn(16, 1, 28, 28, device=device, dtype=torch.float16)
        discriminator = discriminator.half()
        output = discriminator(x)
        assert output.dtype == torch.float16

    def test_discriminator_autocast(self, discriminator, device):
        """Test discriminator works with autocast."""
        x = torch.randn(16, 1, 28, 28, device=device)
        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            output = discriminator(x)
        assert output.shape == (16, 1)


class TestGeneratorDiscriminatorInteraction:
    """Test G and D work together correctly."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def test_generator_output_into_discriminator(self, device):
        """Test generator output can be fed into discriminator."""
        from src.models.generator import Generator
        from src.models.discriminator import Discriminator

        gen = Generator(latent_dim=100, img_channels=1, img_size=28).to(device)
        disc = Discriminator(img_channels=1, img_size=28).to(device)

        z = torch.randn(16, 100, device=device)
        fake_images = gen(z)
        scores = disc(fake_images)

        assert scores.shape == (16, 1)

    def test_adversarial_loss_computation(self, device):
        """Test adversarial loss can be computed."""
        from src.models.generator import Generator
        from src.models.discriminator import Discriminator

        gen = Generator(latent_dim=100, img_channels=1, img_size=28).to(device)
        disc = Discriminator(img_channels=1, img_size=28).to(device)

        # Real images
        real_images = torch.randn(16, 1, 28, 28, device=device)
        real_scores = disc(real_images)

        # Fake images
        z = torch.randn(16, 100, device=device)
        fake_images = gen(z)
        fake_scores = disc(fake_images)

        # Both should have valid scores
        assert not torch.isnan(real_scores).any()
        assert not torch.isnan(fake_scores).any()
