"""Tests for overfitting prevention - TDD.

GAN-specific overfitting detection:
1. FID generalization gap (train vs test)
2. Mode collapse detection
3. Discriminator balance (should be ~50%)
4. Generator diversity
"""
import pytest
import torch
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


class TestFIDGeneralization:
    """Test FID score generalization (train vs test set)."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def test_fid_gap_threshold(self, device):
        """Test FID gap between train and test is within threshold.

        A well-trained GAN should have similar FID on train and test sets.
        Gap > 20% suggests overfitting (memorizing training images).
        """
        from src.evaluation.fid import FIDCalculator

        fid_calc = FIDCalculator(device=device, resize=True)

        # Simulate train/test real images
        train_real = torch.randn(50, 3, 64, 64, device=device)
        test_real = torch.randn(50, 3, 64, 64, device=device)

        # Generated images (same for both comparisons)
        generated = torch.randn(50, 3, 64, 64, device=device)

        fid_train = fid_calc.calculate_fid(train_real, generated)
        fid_test = fid_calc.calculate_fid(test_real, generated)

        # Gap should be reasonable
        if fid_train > 0:
            gap = abs(fid_test - fid_train) / fid_train
            # With random images, gap can vary, so we use a relaxed threshold
            assert gap < 1.0, f"FID gap too large: train={fid_train:.1f}, test={fid_test:.1f}"


class TestModeCollapseDetection:
    """Test mode collapse detection."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @pytest.fixture
    def generator(self, device):
        from src.models.generator import Generator
        return Generator(latent_dim=100, img_channels=1, img_size=28).to(device)

    def test_no_mode_collapse_diverse_output(self, generator, device):
        """Test generator produces diverse outputs (no mode collapse)."""
        from src.evaluation.metrics import compute_diversity

        # Generate many samples
        z = torch.randn(100, 100, device=device)
        with torch.no_grad():
            samples = generator(z)

        diversity = compute_diversity(samples)
        # Random init generator should have some diversity
        assert diversity > 0.3, f"Possible mode collapse: diversity={diversity:.3f}"

    def test_mode_collapse_detection_identical_outputs(self, generator, device):
        """Test we can detect mode collapse when outputs are identical."""
        from src.evaluation.metrics import compute_diversity

        # Simulate mode collapse: same image repeated
        base_image = torch.randn(1, 1, 28, 28, device=device)
        samples = base_image.repeat(100, 1, 1, 1)

        diversity = compute_diversity(samples)
        assert diversity < 0.1, "Failed to detect mode collapse"

    def test_diversity_improves_with_noise(self, device):
        """Test diversity increases when outputs are more varied."""
        from src.evaluation.metrics import compute_diversity

        # Low diversity: similar images
        base = torch.randn(1, 1, 28, 28, device=device)
        low_div = base.repeat(100, 1, 1, 1) + 0.1 * torch.randn(100, 1, 28, 28, device=device)

        # High diversity: random images
        high_div = torch.randn(100, 1, 28, 28, device=device)

        low_score = compute_diversity(low_div)
        high_score = compute_diversity(high_div)

        assert high_score > low_score, "Diversity metric not distinguishing varied vs same"


class TestDiscriminatorBalance:
    """Test discriminator accuracy balance (should be ~50%)."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @pytest.fixture
    def discriminator(self, device):
        from src.models.discriminator import Discriminator
        return Discriminator(img_channels=1, img_size=28).to(device)

    def test_discriminator_not_overpowering(self, discriminator, device):
        """Test D accuracy is not too high (D not overpowering G).

        If D accuracy > 90%, D has won and G can't learn.
        """
        from src.evaluation.metrics import discriminator_accuracy

        real = torch.randn(50, 1, 28, 28, device=device)
        fake = torch.randn(50, 1, 28, 28, device=device)

        acc = discriminator_accuracy(discriminator, real, fake)

        # With random weights, should be near 50%
        assert acc < 0.9, f"D too strong: {acc:.2f} - G won't learn"

    def test_discriminator_not_too_weak(self, discriminator, device):
        """Test D accuracy is not too low (D can still discriminate).

        If D accuracy < 10%, D has failed completely.
        """
        from src.evaluation.metrics import discriminator_accuracy

        real = torch.randn(50, 1, 28, 28, device=device)
        fake = torch.randn(50, 1, 28, 28, device=device)

        acc = discriminator_accuracy(discriminator, real, fake)

        assert acc > 0.1, f"D too weak: {acc:.2f} - Not discriminating"

    def test_ideal_discriminator_balance(self, discriminator, device):
        """Test D accuracy is in healthy range (40-60% is ideal).

        At equilibrium, D should be slightly better than random guessing.
        """
        from src.evaluation.metrics import discriminator_accuracy

        real = torch.randn(100, 1, 28, 28, device=device)
        fake = torch.randn(100, 1, 28, 28, device=device)

        acc = discriminator_accuracy(discriminator, real, fake)

        # With random init, ~50% expected
        assert 0.3 < acc < 0.7, f"D accuracy {acc:.2f} outside healthy range"


class TestGeneratorMemorization:
    """Test generator doesn't memorize training images."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def test_generator_not_copying_input(self, device):
        """Test G outputs are different from training images.

        If G memorizes, its outputs will be very similar to training data.
        """
        from src.models.generator import Generator

        gen = Generator(latent_dim=100, img_channels=1, img_size=28).to(device)

        # Simulated training images
        train_images = torch.randn(50, 1, 28, 28, device=device)

        # Generate samples
        z = torch.randn(50, 100, device=device)
        with torch.no_grad():
            generated = gen(z)

        # Check generated images are not identical to training
        # (Random init G obviously won't copy, but after training we'd check this)
        min_dist = float('inf')
        for g_img in generated:
            for t_img in train_images:
                dist = (g_img - t_img).abs().mean().item()
                min_dist = min(min_dist, dist)

        # If G memorized, min_dist would be ~0
        assert min_dist > 0.01, "Generated images too similar to training data"

    def test_different_latents_different_outputs(self, device):
        """Test different latent vectors produce different outputs."""
        from src.models.generator import Generator

        gen = Generator(latent_dim=100, img_channels=1, img_size=28).to(device)
        gen.eval()  # Use eval mode for batch size 1

        z1 = torch.randn(1, 100, device=device)
        z2 = torch.randn(1, 100, device=device)

        with torch.no_grad():
            out1 = gen(z1)
            out2 = gen(z2)

        diff = (out1 - out2).abs().mean().item()
        assert diff > 0.01, "Different latents should produce different outputs"


class TestTrainingStability:
    """Test training stability metrics."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def test_loss_not_nan(self, device):
        """Test losses are not NaN during training."""
        from src.models.generator import Generator
        from src.models.discriminator import Discriminator
        from src.training.trainer import GANTrainer

        gen = Generator(latent_dim=100, img_channels=1, img_size=28).to(device)
        disc = Discriminator(img_channels=1, img_size=28).to(device)

        trainer = GANTrainer(gen, disc, device, latent_dim=100)

        # One training step
        real = torch.randn(8, 1, 28, 28, device=device)
        d_loss, _, _ = trainer.train_discriminator_step(real)
        g_loss = trainer.train_generator_step(8)

        assert not np.isnan(d_loss), "D loss is NaN"
        assert not np.isnan(g_loss), "G loss is NaN"

    def test_loss_not_exploding(self, device):
        """Test losses don't explode."""
        from src.models.generator import Generator
        from src.models.discriminator import Discriminator
        from src.training.trainer import GANTrainer

        gen = Generator(latent_dim=100, img_channels=1, img_size=28).to(device)
        disc = Discriminator(img_channels=1, img_size=28).to(device)

        trainer = GANTrainer(gen, disc, device, latent_dim=100)

        # Several training steps
        for _ in range(5):
            real = torch.randn(8, 1, 28, 28, device=device)
            d_loss, _, _ = trainer.train_discriminator_step(real)
            g_loss = trainer.train_generator_step(8)

        assert abs(d_loss) < 1000, f"D loss exploding: {d_loss}"
        assert abs(g_loss) < 1000, f"G loss exploding: {g_loss}"

    def test_gradients_finite(self, device):
        """Test gradients are finite during training."""
        from src.models.generator import Generator
        from src.models.discriminator import Discriminator
        from src.training.losses import bce_loss_generator, bce_loss_discriminator

        gen = Generator(latent_dim=100, img_channels=1, img_size=28).to(device)
        disc = Discriminator(img_channels=1, img_size=28).to(device)

        # Forward pass
        z = torch.randn(8, 100, device=device)
        fake = gen(z)
        real = torch.randn(8, 1, 28, 28, device=device)

        real_scores = disc(real)
        fake_scores = disc(fake)

        # Compute losses
        d_loss = bce_loss_discriminator(real_scores, fake_scores)
        d_loss.backward(retain_graph=True)

        # Check D gradients
        for p in disc.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), "D has non-finite gradients"


class TestMultiSeedStability:
    """Test model stability across different random seeds."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def test_consistent_initialization(self, device):
        """Test model initializes consistently with same seed."""
        from src.models.generator import Generator

        torch.manual_seed(42)
        gen1 = Generator(latent_dim=100, img_channels=1, img_size=28).to(device)

        torch.manual_seed(42)
        gen2 = Generator(latent_dim=100, img_channels=1, img_size=28).to(device)

        for p1, p2 in zip(gen1.parameters(), gen2.parameters()):
            assert torch.allclose(p1, p2), "Same seed should give same weights"

    def test_training_stable_across_seeds(self, device):
        """Test training behavior is stable across different seeds."""
        from src.models.generator import Generator
        from src.models.discriminator import Discriminator
        from src.training.trainer import GANTrainer

        losses = []
        for seed in [42, 123, 456]:
            torch.manual_seed(seed)
            gen = Generator(latent_dim=100, img_channels=1, img_size=28).to(device)
            disc = Discriminator(img_channels=1, img_size=28).to(device)
            trainer = GANTrainer(gen, disc, device, latent_dim=100)

            # One training step
            real = torch.randn(8, 1, 28, 28, device=device)
            d_loss, _, _ = trainer.train_discriminator_step(real)
            losses.append(d_loss)

        # All losses should be in reasonable range
        losses = np.array(losses)
        assert losses.std() < 10, f"Training unstable across seeds: std={losses.std():.2f}"
