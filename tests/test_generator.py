"""Tests for Generator architectures - TDD."""
import pytest
import torch
import torch.nn as nn
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.generator import Generator, DCGANGenerator


class TestGenerator:
    """Test Generator base class."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @pytest.fixture
    def generator(self, device):
        return Generator(latent_dim=100, img_channels=1, img_size=28).to(device)

    def test_generator_init(self, generator):
        """Test generator initializes correctly."""
        assert generator is not None
        assert generator.latent_dim == 100
        assert generator.img_channels == 1
        assert generator.img_size == 28

    def test_generator_output_shape(self, generator, device):
        """Test generator produces correct output shape."""
        batch_size = 16
        z = torch.randn(batch_size, 100, device=device)
        output = generator(z)
        assert output.shape == (batch_size, 1, 28, 28)

    def test_generator_output_range(self, generator, device):
        """Test generator output is in [-1, 1] range (tanh activation)."""
        z = torch.randn(32, 100, device=device)
        output = generator(z)
        assert output.min() >= -1.0
        assert output.max() <= 1.0

    def test_generator_different_batch_sizes(self, generator, device):
        """Test generator works with different batch sizes."""
        generator.eval()  # Use eval mode to avoid BatchNorm issues with batch_size=1
        for batch_size in [1, 8, 32, 64]:
            z = torch.randn(batch_size, 100, device=device)
            output = generator(z)
            assert output.shape == (batch_size, 1, 28, 28)

    def test_generator_gradient_flow(self, generator, device):
        """Test gradients flow through generator."""
        z = torch.randn(8, 100, device=device, requires_grad=True)
        output = generator(z)
        loss = output.mean()
        loss.backward()
        assert z.grad is not None
        assert z.grad.shape == z.shape

    def test_generator_parameters_trainable(self, generator):
        """Test all parameters are trainable."""
        for param in generator.parameters():
            assert param.requires_grad

    def test_generator_has_weights(self, generator):
        """Test generator has learnable weights."""
        total_params = sum(p.numel() for p in generator.parameters())
        assert total_params > 0


class TestDCGANGenerator:
    """Test DCGAN-specific generator."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @pytest.fixture
    def dcgan_generator(self, device):
        return DCGANGenerator(latent_dim=100, img_channels=1, img_size=28).to(device)

    def test_dcgan_architecture(self, dcgan_generator):
        """Test DCGAN has proper architecture (ConvTranspose layers)."""
        has_conv_transpose = False
        for module in dcgan_generator.modules():
            if isinstance(module, nn.ConvTranspose2d):
                has_conv_transpose = True
                break
        assert has_conv_transpose, "DCGAN should use ConvTranspose2d layers"

    def test_dcgan_uses_batchnorm(self, dcgan_generator):
        """Test DCGAN uses BatchNorm."""
        has_batchnorm = False
        for module in dcgan_generator.modules():
            if isinstance(module, nn.BatchNorm2d):
                has_batchnorm = True
                break
        assert has_batchnorm, "DCGAN should use BatchNorm2d"

    def test_dcgan_output_shape_28x28(self, dcgan_generator, device):
        """Test DCGAN produces 28x28 images (MNIST)."""
        z = torch.randn(16, 100, device=device)
        output = dcgan_generator(z)
        assert output.shape == (16, 1, 28, 28)

    def test_dcgan_32x32_output(self, device):
        """Test DCGAN can produce 32x32 images."""
        gen = DCGANGenerator(latent_dim=100, img_channels=3, img_size=32).to(device)
        z = torch.randn(8, 100, device=device)
        output = gen(z)
        assert output.shape == (8, 3, 32, 32)

    def test_dcgan_64x64_output(self, device):
        """Test DCGAN can produce 64x64 images."""
        gen = DCGANGenerator(latent_dim=128, img_channels=3, img_size=64).to(device)
        z = torch.randn(8, 128, device=device)
        output = gen(z)
        assert output.shape == (8, 3, 64, 64)

    def test_dcgan_deterministic_with_seed(self, dcgan_generator, device):
        """Test same latent vector produces same output."""
        dcgan_generator.eval()  # Use eval mode for deterministic BatchNorm
        torch.manual_seed(42)
        z = torch.randn(4, 100, device=device)
        with torch.no_grad():
            output1 = dcgan_generator(z.clone())
            output2 = dcgan_generator(z.clone())
        # Allow small numerical tolerance
        assert torch.allclose(output1, output2, atol=1e-5)


class TestGeneratorMixedPrecision:
    """Test generator with mixed precision (FP16)."""

    @pytest.fixture
    def device(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA required for mixed precision tests")
        return torch.device('cuda')

    @pytest.fixture
    def generator(self, device):
        return Generator(latent_dim=100, img_channels=1, img_size=28).to(device)

    def test_generator_fp16_forward(self, generator, device):
        """Test generator works with FP16 input."""
        z = torch.randn(16, 100, device=device, dtype=torch.float16)
        generator = generator.half()
        output = generator(z)
        assert output.dtype == torch.float16

    def test_generator_autocast(self, generator, device):
        """Test generator works with autocast."""
        z = torch.randn(16, 100, device=device)
        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            output = generator(z)
        # Output may be fp16 or fp32 depending on operations
        assert output.shape == (16, 1, 28, 28)
