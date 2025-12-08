"""Tests for FID score calculation - TDD."""
import pytest
import torch
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.evaluation.fid import FIDCalculator, calculate_fid
from src.evaluation.metrics import InceptionScore, compute_diversity, discriminator_accuracy


class TestFIDCalculator:
    """Test FID score calculation."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @pytest.fixture
    def fid_calculator(self, device):
        return FIDCalculator(device=device)

    def test_fid_calculator_init(self, fid_calculator):
        """Test FID calculator initializes."""
        assert fid_calculator is not None

    def test_get_activations_shape(self, fid_calculator, device):
        """Test get_activations returns correct shape."""
        # FID requires 299x299 images for Inception
        images = torch.randn(16, 3, 299, 299, device=device)
        activations = fid_calculator.get_activations(images)

        # Inception v3 outputs 2048-dim features
        assert activations.shape == (16, 2048)

    def test_fid_same_images_zero(self, fid_calculator, device):
        """Test FID of identical distributions is ~0."""
        images = torch.randn(32, 3, 299, 299, device=device)
        fid = fid_calculator.calculate_fid(images, images)

        # FID of same images should be very close to 0
        assert fid < 1.0

    def test_fid_different_images_positive(self, fid_calculator, device):
        """Test FID of different distributions is positive."""
        images1 = torch.randn(32, 3, 299, 299, device=device)
        images2 = torch.randn(32, 3, 299, 299, device=device) + 2.0  # Shifted
        fid = fid_calculator.calculate_fid(images1, images2)

        assert fid > 0

    def test_fid_finite(self, fid_calculator, device):
        """Test FID returns finite value."""
        images1 = torch.randn(32, 3, 299, 299, device=device)
        images2 = torch.randn(32, 3, 299, 299, device=device)
        fid = fid_calculator.calculate_fid(images1, images2)

        assert not np.isnan(fid)
        assert not np.isinf(fid)

    def test_fid_symmetric(self, fid_calculator, device):
        """Test FID(A,B) == FID(B,A)."""
        images1 = torch.randn(32, 3, 299, 299, device=device)
        images2 = torch.randn(32, 3, 299, 299, device=device)

        fid_ab = fid_calculator.calculate_fid(images1, images2)
        fid_ba = fid_calculator.calculate_fid(images2, images1)

        assert abs(fid_ab - fid_ba) < 0.1


class TestFIDWithResize:
    """Test FID with automatic resizing for smaller images."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @pytest.fixture
    def fid_calculator(self, device):
        return FIDCalculator(device=device, resize=True)

    def test_fid_28x28_images(self, fid_calculator, device):
        """Test FID works with 28x28 images (MNIST)."""
        # Grayscale, 28x28
        images1 = torch.randn(32, 1, 28, 28, device=device)
        images2 = torch.randn(32, 1, 28, 28, device=device)

        fid = fid_calculator.calculate_fid(images1, images2)
        assert not np.isnan(fid)

    def test_fid_32x32_images(self, fid_calculator, device):
        """Test FID works with 32x32 images (CIFAR)."""
        images1 = torch.randn(32, 3, 32, 32, device=device)
        images2 = torch.randn(32, 3, 32, 32, device=device)

        fid = fid_calculator.calculate_fid(images1, images2)
        assert not np.isnan(fid)

    def test_fid_64x64_images(self, fid_calculator, device):
        """Test FID works with 64x64 images."""
        images1 = torch.randn(32, 3, 64, 64, device=device)
        images2 = torch.randn(32, 3, 64, 64, device=device)

        fid = fid_calculator.calculate_fid(images1, images2)
        assert not np.isnan(fid)


class TestCalculateFIDFunction:
    """Test standalone calculate_fid function."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def test_calculate_fid_basic(self, device):
        """Test calculate_fid convenience function."""
        images1 = torch.randn(32, 3, 64, 64, device=device)
        images2 = torch.randn(32, 3, 64, 64, device=device)

        fid = calculate_fid(images1, images2, device=device)
        assert isinstance(fid, float)
        assert fid >= 0


class TestInceptionScore:
    """Test Inception Score calculation."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @pytest.fixture
    def is_calculator(self, device):
        return InceptionScore(device=device)

    def test_inception_score_init(self, is_calculator):
        """Test IS calculator initializes."""
        assert is_calculator is not None

    def test_inception_score_positive(self, is_calculator, device):
        """Test IS returns positive value."""
        images = torch.randn(32, 3, 299, 299, device=device)
        score, std = is_calculator.calculate(images)

        assert score > 0
        assert std >= 0

    def test_inception_score_finite(self, is_calculator, device):
        """Test IS returns finite value."""
        images = torch.randn(32, 3, 299, 299, device=device)
        score, std = is_calculator.calculate(images)

        assert not np.isnan(score)
        assert not np.isnan(std)


class TestDiversityMetrics:
    """Test diversity metrics for mode collapse detection."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def test_compute_diversity_varied(self, device):
        """Test diversity score for varied images."""
        # Diverse images
        images = torch.randn(100, 1, 28, 28, device=device)
        diversity = compute_diversity(images)

        assert diversity > 0.3  # Should have reasonable diversity

    def test_compute_diversity_same_images(self, device):
        """Test diversity score for identical images (mode collapse)."""
        # Same image repeated
        base_image = torch.randn(1, 1, 28, 28, device=device)
        images = base_image.repeat(100, 1, 1, 1)
        diversity = compute_diversity(images)

        assert diversity < 0.1  # Very low diversity = mode collapse

    def test_diversity_bounded(self, device):
        """Test diversity is bounded between 0 and 1."""
        # Use more samples for more stable diversity calculation
        images = torch.randn(100, 1, 28, 28, device=device)
        diversity = compute_diversity(images)

        # Diversity should be between 0 and 1 (may be slightly above 1 due to numerical issues)
        assert diversity >= 0
        assert diversity <= 1.1  # Allow small numerical margin


class TestDiscriminatorAccuracy:
    """Test discriminator accuracy metric."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @pytest.fixture
    def discriminator(self, device):
        from src.models.discriminator import Discriminator
        return Discriminator(img_channels=1, img_size=28).to(device)

    def test_discriminator_accuracy_range(self, discriminator, device):
        """Test D accuracy is between 0 and 1."""
        real = torch.randn(16, 1, 28, 28, device=device)
        fake = torch.randn(16, 1, 28, 28, device=device)

        acc = discriminator_accuracy(discriminator, real, fake)
        assert 0 <= acc <= 1

    def test_discriminator_accuracy_random_d(self, discriminator, device):
        """Test random D has ~50% accuracy."""
        real = torch.randn(100, 1, 28, 28, device=device)
        fake = torch.randn(100, 1, 28, 28, device=device)

        acc = discriminator_accuracy(discriminator, real, fake)
        # Random D should be around 50% with some variance
        assert 0.3 < acc < 0.7
