"""Tests for GAN training loop - TDD."""
import pytest
import torch
import torch.nn as nn
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.training.trainer import GANTrainer
from src.models.generator import Generator
from src.models.discriminator import Discriminator


class TestGANTrainer:
    """Test GANTrainer class."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @pytest.fixture
    def models(self, device):
        gen = Generator(latent_dim=100, img_channels=1, img_size=28).to(device)
        disc = Discriminator(img_channels=1, img_size=28).to(device)
        return gen, disc

    @pytest.fixture
    def trainer(self, models, device):
        gen, disc = models
        return GANTrainer(
            generator=gen,
            discriminator=disc,
            device=device,
            latent_dim=100,
            lr_g=0.0002,
            lr_d=0.0002
        )

    def test_trainer_init(self, trainer):
        """Test trainer initializes correctly."""
        assert trainer is not None
        assert trainer.generator is not None
        assert trainer.discriminator is not None

    def test_trainer_has_optimizers(self, trainer):
        """Test trainer has optimizers for G and D."""
        assert trainer.g_optimizer is not None
        assert trainer.d_optimizer is not None

    def test_train_discriminator_step(self, trainer, device):
        """Test single discriminator training step."""
        real_images = torch.randn(16, 1, 28, 28, device=device)
        d_loss, d_real, d_fake = trainer.train_discriminator_step(real_images)

        assert isinstance(d_loss, float)
        assert isinstance(d_real, float)
        assert isinstance(d_fake, float)
        assert not torch.isnan(torch.tensor(d_loss))

    def test_train_generator_step(self, trainer, device):
        """Test single generator training step."""
        batch_size = 16
        g_loss = trainer.train_generator_step(batch_size)

        assert isinstance(g_loss, float)
        assert not torch.isnan(torch.tensor(g_loss))

    def test_train_epoch(self, trainer, device):
        """Test training for one epoch."""
        # Create simple dataloader
        fake_data = torch.randn(64, 1, 28, 28)
        dataloader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(fake_data),
            batch_size=16
        )

        losses = trainer.train_epoch(dataloader)

        assert 'g_loss' in losses
        assert 'd_loss' in losses
        assert len(losses['g_loss']) > 0
        assert len(losses['d_loss']) > 0

    def test_generate_samples(self, trainer, device):
        """Test sample generation."""
        samples = trainer.generate_samples(n_samples=16)

        assert samples.shape == (16, 1, 28, 28)
        assert samples.min() >= -1.0
        assert samples.max() <= 1.0

    def test_generate_samples_deterministic(self, trainer, device):
        """Test deterministic generation with seed."""
        samples1 = trainer.generate_samples(n_samples=8, seed=42)
        samples2 = trainer.generate_samples(n_samples=8, seed=42)

        assert torch.allclose(samples1, samples2)


class TestGANTrainerWGAN:
    """Test WGAN-GP training mode."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @pytest.fixture
    def trainer_wgan(self, device):
        gen = Generator(latent_dim=100, img_channels=1, img_size=28).to(device)
        disc = Discriminator(img_channels=1, img_size=28).to(device)
        return GANTrainer(
            generator=gen,
            discriminator=disc,
            device=device,
            latent_dim=100,
            loss_type='wgan-gp',
            lambda_gp=10.0,
            n_critic=5
        )

    def test_wgan_init(self, trainer_wgan):
        """Test WGAN trainer initializes correctly."""
        assert trainer_wgan.loss_type == 'wgan-gp'
        assert trainer_wgan.lambda_gp == 10.0
        assert trainer_wgan.n_critic == 5

    def test_wgan_discriminator_step(self, trainer_wgan, device):
        """Test WGAN discriminator step includes GP."""
        real_images = torch.randn(8, 1, 28, 28, device=device)
        d_loss, d_real, d_fake = trainer_wgan.train_discriminator_step(real_images)

        assert isinstance(d_loss, float)
        assert not torch.isnan(torch.tensor(d_loss))


class TestMixedPrecisionTraining:
    """Test mixed precision (FP16) training."""

    @pytest.fixture
    def device(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA required for mixed precision tests")
        return torch.device('cuda')

    @pytest.fixture
    def trainer_amp(self, device):
        gen = Generator(latent_dim=100, img_channels=1, img_size=28).to(device)
        disc = Discriminator(img_channels=1, img_size=28).to(device)
        return GANTrainer(
            generator=gen,
            discriminator=disc,
            device=device,
            latent_dim=100,
            use_amp=True
        )

    def test_amp_trainer_init(self, trainer_amp):
        """Test AMP trainer has scaler."""
        assert trainer_amp.use_amp
        assert trainer_amp.scaler is not None

    def test_amp_training_step(self, trainer_amp, device):
        """Test AMP training step works."""
        real_images = torch.randn(16, 1, 28, 28, device=device)
        d_loss, _, _ = trainer_amp.train_discriminator_step(real_images)
        g_loss = trainer_amp.train_generator_step(16)

        assert not torch.isnan(torch.tensor(d_loss))
        assert not torch.isnan(torch.tensor(g_loss))


class TestTrainingHistory:
    """Test training history tracking."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @pytest.fixture
    def trainer(self, device):
        gen = Generator(latent_dim=100, img_channels=1, img_size=28).to(device)
        disc = Discriminator(img_channels=1, img_size=28).to(device)
        return GANTrainer(
            generator=gen,
            discriminator=disc,
            device=device,
            latent_dim=100
        )

    def test_history_tracking(self, trainer, device):
        """Test trainer tracks loss history."""
        fake_data = torch.randn(32, 1, 28, 28)
        dataloader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(fake_data),
            batch_size=16
        )

        # Train for 2 epochs
        trainer.train(dataloader, epochs=2)

        assert len(trainer.history['g_loss']) == 2
        assert len(trainer.history['d_loss']) == 2

    def test_get_history(self, trainer, device):
        """Test get_history returns training history."""
        fake_data = torch.randn(32, 1, 28, 28)
        dataloader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(fake_data),
            batch_size=16
        )

        trainer.train(dataloader, epochs=1)
        history = trainer.get_history()

        assert 'g_loss' in history
        assert 'd_loss' in history


class TestCheckpointing:
    """Test model checkpointing."""

    @pytest.fixture
    def device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @pytest.fixture
    def trainer(self, device):
        gen = Generator(latent_dim=100, img_channels=1, img_size=28).to(device)
        disc = Discriminator(img_channels=1, img_size=28).to(device)
        return GANTrainer(
            generator=gen,
            discriminator=disc,
            device=device,
            latent_dim=100
        )

    def test_save_checkpoint(self, trainer, device, tmp_path):
        """Test saving checkpoint."""
        checkpoint_path = tmp_path / "checkpoint.pt"
        trainer.save_checkpoint(str(checkpoint_path))
        assert checkpoint_path.exists()

    def test_load_checkpoint(self, trainer, device, tmp_path):
        """Test loading checkpoint."""
        checkpoint_path = tmp_path / "checkpoint.pt"

        # Save initial state
        trainer.save_checkpoint(str(checkpoint_path))

        # Create new trainer and load
        gen2 = Generator(latent_dim=100, img_channels=1, img_size=28).to(device)
        disc2 = Discriminator(img_channels=1, img_size=28).to(device)
        trainer2 = GANTrainer(
            generator=gen2,
            discriminator=disc2,
            device=device,
            latent_dim=100
        )
        trainer2.load_checkpoint(str(checkpoint_path))

        # Verify weights are same
        for p1, p2 in zip(trainer.generator.parameters(), trainer2.generator.parameters()):
            assert torch.allclose(p1, p2)
