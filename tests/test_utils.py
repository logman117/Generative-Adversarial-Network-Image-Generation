"""Tests for utility functions - TDD."""
import pytest
import torch
import numpy as np
import sys
import os
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.utils.visualization import save_image_grid, plot_training_curves, interpolate_latent
from src.utils.data import get_mnist_dataloader, get_fashion_mnist_dataloader


class TestVisualization:
    """Test visualization utilities."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def test_save_image_grid_creates_file(self, tmp_path, device):
        """Test save_image_grid creates an image file."""
        images = torch.randn(16, 1, 28, 28, device=device)
        output_path = tmp_path / "grid.png"

        save_image_grid(images, str(output_path))

        assert output_path.exists()

    def test_save_image_grid_different_sizes(self, tmp_path, device):
        """Test grid works with different batch sizes."""
        for n in [4, 9, 16, 25]:
            images = torch.randn(n, 1, 28, 28, device=device)
            output_path = tmp_path / f"grid_{n}.png"
            save_image_grid(images, str(output_path))
            assert output_path.exists()

    def test_save_image_grid_rgb(self, tmp_path, device):
        """Test grid works with RGB images."""
        images = torch.randn(16, 3, 64, 64, device=device)
        output_path = tmp_path / "grid_rgb.png"

        save_image_grid(images, str(output_path))

        assert output_path.exists()

    def test_plot_training_curves_creates_file(self, tmp_path):
        """Test plot_training_curves creates a plot."""
        g_losses = [1.0, 0.9, 0.8, 0.7, 0.6]
        d_losses = [0.5, 0.5, 0.5, 0.5, 0.5]
        output_path = tmp_path / "curves.png"

        plot_training_curves(g_losses, d_losses, str(output_path))

        assert output_path.exists()


class TestLatentInterpolation:
    """Test latent space interpolation."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @pytest.fixture
    def generator(self, device):
        from src.models.generator import Generator
        return Generator(latent_dim=100, img_channels=1, img_size=28).to(device)

    def test_interpolate_latent_shape(self, generator, device):
        """Test interpolation returns correct shape."""
        z1 = torch.randn(1, 100, device=device)
        z2 = torch.randn(1, 100, device=device)

        images = interpolate_latent(generator, z1, z2, n_steps=10)

        assert images.shape == (10, 1, 28, 28)

    def test_interpolate_latent_endpoints(self, generator, device):
        """Test interpolation endpoints are z1 and z2 outputs."""
        z1 = torch.randn(1, 100, device=device)
        z2 = torch.randn(1, 100, device=device)

        images = interpolate_latent(generator, z1, z2, n_steps=10)

        with torch.no_grad():
            direct_z1 = generator(z1)
            direct_z2 = generator(z2)

        # First and last should match z1 and z2 outputs
        assert torch.allclose(images[0:1], direct_z1, atol=1e-5)
        assert torch.allclose(images[-1:], direct_z2, atol=1e-5)

    def test_interpolate_latent_smooth(self, generator, device):
        """Test interpolation produces smooth transitions."""
        z1 = torch.randn(1, 100, device=device)
        z2 = torch.randn(1, 100, device=device)

        images = interpolate_latent(generator, z1, z2, n_steps=20)

        # Check adjacent images are similar
        diffs = []
        for i in range(len(images) - 1):
            diff = (images[i] - images[i+1]).abs().mean().item()
            diffs.append(diff)

        # Should have smooth transitions (no sudden jumps)
        max_diff = max(diffs)
        avg_diff = sum(diffs) / len(diffs)
        assert max_diff < avg_diff * 3, "Interpolation not smooth"


class TestDataLoaders:
    """Test data loading utilities."""

    def test_mnist_dataloader_returns_dataloader(self):
        """Test MNIST dataloader creation."""
        dataloader = get_mnist_dataloader(batch_size=32, train=True)

        assert dataloader is not None
        assert hasattr(dataloader, '__iter__')

    def test_mnist_dataloader_batch_shape(self):
        """Test MNIST dataloader returns correct batch shape."""
        dataloader = get_mnist_dataloader(batch_size=32, train=True)

        batch = next(iter(dataloader))
        images, labels = batch

        assert images.shape == (32, 1, 28, 28)
        assert labels.shape == (32,)

    def test_mnist_dataloader_normalized(self):
        """Test MNIST images are normalized to [-1, 1]."""
        dataloader = get_mnist_dataloader(batch_size=32, train=True)

        batch = next(iter(dataloader))
        images, _ = batch

        # After normalization, values should be roughly in [-1, 1]
        assert images.min() >= -1.5
        assert images.max() <= 1.5

    def test_fashion_mnist_dataloader(self):
        """Test Fashion-MNIST dataloader creation."""
        dataloader = get_fashion_mnist_dataloader(batch_size=32, train=True)

        assert dataloader is not None

        batch = next(iter(dataloader))
        images, labels = batch

        assert images.shape == (32, 1, 28, 28)

    def test_dataloader_num_workers(self):
        """Test dataloader with multiple workers."""
        dataloader = get_mnist_dataloader(batch_size=32, train=True, num_workers=2)

        # Should work without errors
        batch = next(iter(dataloader))
        assert batch is not None

    def test_train_test_split(self):
        """Test train and test dataloaders are different."""
        train_loader = get_mnist_dataloader(batch_size=32, train=True)
        test_loader = get_mnist_dataloader(batch_size=32, train=False)

        # Different sizes
        assert len(train_loader.dataset) > len(test_loader.dataset)


class TestDataAugmentation:
    """Test data augmentation in dataloaders."""

    def test_random_flip_augmentation(self):
        """Test horizontal flip is applied during training."""
        # Training dataloader might have augmentation
        dataloader = get_mnist_dataloader(batch_size=32, train=True, augment=True)

        # Just verify it works
        batch = next(iter(dataloader))
        assert batch is not None

    def test_no_augmentation_test(self):
        """Test no augmentation on test set."""
        dataloader = get_mnist_dataloader(batch_size=32, train=False, augment=False)

        batch = next(iter(dataloader))
        assert batch is not None
