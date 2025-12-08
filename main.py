"""Image Generation with GANs - Enhanced Demo Script.

Supports multiple datasets including CelebA (faces), CIFAR-10, STL-10, and more.

Usage:
    python main.py                        # Train on MNIST (default, quick)
    python main.py --dataset celeba       # Train on CelebA faces (64x64)
    python main.py --dataset cifar10      # Train on CIFAR-10 (32x32 RGB)
    python main.py --dataset stl10        # Train on STL-10 (64x64 RGB)
    python main.py --dataset flowers      # Train on Flowers102 (64x64 RGB)
    python main.py --epochs 50            # Train for 50 epochs
    python main.py --quick                # Quick demo (5 epochs)
    python main.py --optimize             # Run Optuna hyperparameter optimization
"""
import argparse
import os
import sys
import torch
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.models.generator import Generator, DCGANGenerator
from src.models.discriminator import Discriminator, DCGANDiscriminator
from src.training.trainer import GANTrainer
from src.utils.data import (
    get_mnist_dataloader, get_fashion_mnist_dataloader, get_cifar10_dataloader,
    get_celeba_dataloader, get_stl10_dataloader, get_flowers102_dataloader,
    DATASET_CONFIGS, get_dataloader
)
from src.utils.visualization import save_image_grid, plot_training_curves, plot_latent_interpolation
from src.evaluation.metrics import compute_diversity, discriminator_accuracy


def get_dataset_config(dataset_name: str):
    """Get dataset-specific configuration."""
    configs = {
        'mnist': {'img_channels': 1, 'img_size': 28, 'description': 'Handwritten digits'},
        'fashion': {'img_channels': 1, 'img_size': 28, 'description': 'Fashion items'},
        'cifar10': {'img_channels': 3, 'img_size': 32, 'description': 'Natural images'},
        'celeba': {'img_channels': 3, 'img_size': 64, 'description': 'Celebrity faces'},
        'stl10': {'img_channels': 3, 'img_size': 64, 'description': 'Natural images (STL-10)'},
        'flowers': {'img_channels': 3, 'img_size': 64, 'description': 'Flower images'},
    }
    return configs.get(dataset_name, configs['mnist'])


def load_dataset(dataset_name: str, batch_size: int, num_workers: int, img_size: int = None):
    """Load train and test dataloaders for a dataset."""
    config = get_dataset_config(dataset_name)
    img_size = img_size or config['img_size']

    if dataset_name == 'mnist':
        train_loader = get_mnist_dataloader(batch_size=batch_size, train=True, num_workers=num_workers)
        test_loader = get_mnist_dataloader(batch_size=batch_size, train=False, num_workers=num_workers)
    elif dataset_name == 'fashion':
        train_loader = get_fashion_mnist_dataloader(batch_size=batch_size, train=True, num_workers=num_workers)
        test_loader = get_fashion_mnist_dataloader(batch_size=batch_size, train=False, num_workers=num_workers)
    elif dataset_name == 'cifar10':
        train_loader = get_cifar10_dataloader(batch_size=batch_size, train=True, num_workers=num_workers)
        test_loader = get_cifar10_dataloader(batch_size=batch_size, train=False, num_workers=num_workers)
    elif dataset_name == 'celeba':
        train_loader = get_celeba_dataloader(batch_size=batch_size, img_size=img_size, num_workers=num_workers)
        test_loader = train_loader  # CelebA uses same loader (no explicit test split for GAN)
    elif dataset_name == 'stl10':
        train_loader = get_stl10_dataloader(batch_size=batch_size, img_size=img_size, split='unlabeled', num_workers=num_workers)
        test_loader = get_stl10_dataloader(batch_size=batch_size, img_size=img_size, split='test', num_workers=num_workers)
    elif dataset_name == 'flowers':
        train_loader = get_flowers102_dataloader(batch_size=batch_size, img_size=img_size, train=True, num_workers=num_workers)
        test_loader = get_flowers102_dataloader(batch_size=batch_size, img_size=img_size, train=False, num_workers=num_workers)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    return train_loader, test_loader, config


def train_gan(args):
    """Train GAN with specified configuration."""
    print("=" * 60)
    print("Image Generation with GANs - Enhanced")
    print("=" * 60)

    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Create results directory
    results_dir = Path(args.results_dir) / args.dataset
    results_dir.mkdir(exist_ok=True, parents=True)

    # Load dataset
    print(f"\nLoading {args.dataset.upper()} dataset...")
    train_loader, test_loader, config = load_dataset(
        args.dataset, args.batch_size, args.num_workers, args.img_size
    )

    img_channels = config['img_channels']
    img_size = args.img_size or config['img_size']

    print(f"Dataset: {config['description']}")
    print(f"Image size: {img_size}x{img_size}, Channels: {img_channels}")
    print(f"Training samples: {len(train_loader.dataset)}")

    # Initialize models
    print(f"\nInitializing DCGAN models (latent_dim={args.latent_dim})...")
    generator = DCGANGenerator(
        latent_dim=args.latent_dim,
        img_channels=img_channels,
        img_size=img_size
    ).to(device)

    discriminator = DCGANDiscriminator(
        img_channels=img_channels,
        img_size=img_size
    ).to(device)

    # Apply DCGAN weight initialization
    generator.apply(DCGANGenerator.weights_init)
    discriminator.apply(DCGANDiscriminator.weights_init)

    g_params = sum(p.numel() for p in generator.parameters())
    d_params = sum(p.numel() for p in discriminator.parameters())
    print(f"Generator parameters: {g_params:,}")
    print(f"Discriminator parameters: {d_params:,}")

    # Create trainer
    print(f"\nTraining configuration:")
    print(f"  Loss type: {args.loss_type}")
    print(f"  Learning rate (G): {args.lr_g}")
    print(f"  Learning rate (D): {args.lr_d}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Mixed precision: {args.use_amp}")

    if args.loss_type == 'wgan-gp':
        print(f"  Gradient penalty: {args.lambda_gp}")
        print(f"  Critic iterations: {args.n_critic}")

    trainer = GANTrainer(
        generator=generator,
        discriminator=discriminator,
        device=device,
        latent_dim=args.latent_dim,
        lr_g=args.lr_g,
        lr_d=args.lr_d,
        loss_type=args.loss_type,
        lambda_gp=args.lambda_gp,
        n_critic=args.n_critic,
        use_amp=args.use_amp
    )

    # Training callback to save samples
    def epoch_callback(epoch, history):
        if (epoch + 1) % args.save_every == 0 or epoch == 0:
            samples = trainer.generate_samples(n_samples=64, seed=42)
            save_image_grid(
                samples,
                str(results_dir / f"samples_epoch_{epoch+1:03d}.png"),
                nrow=8,
                title=f"Epoch {epoch+1}"
            )
            print(f"  Saved samples to {results_dir}/samples_epoch_{epoch+1:03d}.png")

    # Train
    print(f"\n{'='*60}")
    print("Starting training...")
    print("=" * 60)

    history = trainer.train(
        dataloader=train_loader,
        epochs=args.epochs,
        verbose=True,
        save_every=args.save_every,
        save_path=str(results_dir),
        callback=epoch_callback
    )

    # Save final checkpoint
    trainer.save_checkpoint(str(results_dir / "final_checkpoint.pt"))
    print(f"\nSaved checkpoint to {results_dir}/final_checkpoint.pt")

    # Generate final samples
    print("\nGenerating final samples...")
    final_samples = trainer.generate_samples(n_samples=64, seed=123)
    save_image_grid(
        final_samples,
        str(results_dir / "final_samples.png"),
        nrow=8,
        title=f"Final Generated Samples ({args.dataset.upper()})"
    )

    # Plot training curves
    plot_training_curves(
        history['g_loss'],
        history['d_loss'],
        str(results_dir / "training_curves.png"),
        title=f"{args.loss_type.upper()} Training Curves ({args.dataset.upper()})"
    )
    print(f"Saved training curves to {results_dir}/training_curves.png")

    # Generate latent interpolation
    print("\nGenerating latent space interpolation...")
    plot_latent_interpolation(
        generator,
        args.latent_dim,
        n_rows=5,
        n_cols=10,
        path=str(results_dir / "latent_interpolation.png"),
        seed=42
    )
    print(f"Saved interpolation to {results_dir}/latent_interpolation.png")

    # Evaluate
    print("\n" + "=" * 60)
    print("Evaluation")
    print("=" * 60)

    # Generate samples for evaluation
    eval_samples = trainer.generate_samples(n_samples=500, seed=42)

    # Diversity score
    diversity = compute_diversity(eval_samples)
    print(f"Diversity Score: {diversity:.4f}")

    if diversity < 0.3:
        print("  WARNING: Low diversity may indicate mode collapse!")
    else:
        print("  OK: Good diversity in generated samples")

    # Discriminator accuracy
    try:
        test_batch = next(iter(test_loader))[0][:100].to(device)
        fake_batch = eval_samples[:100]
        d_acc = discriminator_accuracy(discriminator, test_batch, fake_batch)
        print(f"Discriminator Accuracy: {d_acc:.2%}")

        if 0.4 < d_acc < 0.6:
            print("  OK: D accuracy near 50% indicates good G/D balance")
        elif d_acc > 0.8:
            print("  WARNING: D too strong - generator may not be learning")
        elif d_acc < 0.2:
            print("  WARNING: D too weak - mode collapse possible")
    except Exception as e:
        print(f"  Could not compute D accuracy: {e}")

    # Summary
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Dataset: {args.dataset.upper()}")
    print(f"Final G Loss: {history['g_loss'][-1]:.4f}")
    print(f"Final D Loss: {history['d_loss'][-1]:.4f}")
    print(f"Diversity: {diversity:.4f}")
    print(f"\nResults saved to: {results_dir.absolute()}")

    return history


def optimize_hyperparameters(args):
    """Run Optuna hyperparameter optimization."""
    import optuna

    print("=" * 60)
    print("Hyperparameter Optimization with Optuna")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load data
    train_loader, test_loader, config = load_dataset(
        args.dataset, batch_size=64, num_workers=args.num_workers, img_size=args.img_size
    )
    img_channels = config['img_channels']
    img_size = args.img_size or config['img_size']
    test_images = next(iter(test_loader))[0][:100].to(device)

    def objective(trial):
        # Hyperparameters to optimize
        latent_dim = trial.suggest_int('latent_dim', 50, 200)
        lr_g = trial.suggest_float('lr_g', 1e-5, 1e-3, log=True)
        lr_d = trial.suggest_float('lr_d', 1e-5, 1e-3, log=True)
        loss_type = trial.suggest_categorical('loss_type', ['bce', 'wgan-gp'])

        if loss_type == 'wgan-gp':
            lambda_gp = trial.suggest_float('lambda_gp', 1.0, 20.0)
            n_critic = trial.suggest_int('n_critic', 1, 5)
        else:
            lambda_gp = 10.0
            n_critic = 1

        # Create models
        generator = DCGANGenerator(latent_dim=latent_dim, img_channels=img_channels, img_size=img_size).to(device)
        discriminator = DCGANDiscriminator(img_channels=img_channels, img_size=img_size).to(device)
        generator.apply(DCGANGenerator.weights_init)
        discriminator.apply(DCGANDiscriminator.weights_init)

        # Create trainer - disable AMP for WGAN-GP (gradient penalty doesn't work well with AMP)
        use_amp = (loss_type != 'wgan-gp')
        trainer = GANTrainer(
            generator=generator,
            discriminator=discriminator,
            device=device,
            latent_dim=latent_dim,
            lr_g=lr_g,
            lr_d=lr_d,
            loss_type=loss_type,
            lambda_gp=lambda_gp,
            n_critic=n_critic,
            use_amp=use_amp
        )

        # Train for a few epochs
        trainer.train(train_loader, epochs=10, verbose=False)

        # Evaluate
        samples = trainer.generate_samples(100)
        diversity = compute_diversity(samples)
        d_acc = discriminator_accuracy(discriminator, test_images, samples)

        # Score: maximize diversity, prefer D accuracy near 0.5
        d_acc_penalty = abs(d_acc - 0.5) * 2
        score = diversity * (1 - d_acc_penalty)

        return score

    # Run optimization
    n_trials = int(os.environ.get('OPTUNA_TRIALS', args.n_trials))
    print(f"Running {n_trials} optimization trials...")

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    # Results
    print("\n" + "=" * 60)
    print("Optimization Results")
    print("=" * 60)
    print(f"Best trial score: {study.best_trial.value:.4f}")
    print("\nBest hyperparameters:")
    for key, value in study.best_trial.params.items():
        print(f"  {key}: {value}")

    # Train final model with best params
    print("\nTraining final model with best hyperparameters...")
    best_args = argparse.Namespace(**vars(args))
    best_args.latent_dim = study.best_trial.params['latent_dim']
    best_args.lr_g = study.best_trial.params['lr_g']
    best_args.lr_d = study.best_trial.params['lr_d']
    best_args.loss_type = study.best_trial.params['loss_type']
    if best_args.loss_type == 'wgan-gp':
        best_args.lambda_gp = study.best_trial.params['lambda_gp']
        best_args.n_critic = study.best_trial.params['n_critic']
        best_args.use_amp = False  # Disable AMP for WGAN-GP
    best_args.epochs = 50  # Train longer for final model

    train_gan(best_args)

    return study


def list_datasets():
    """Print available datasets."""
    print("\nAvailable Datasets:")
    print("-" * 60)
    for name, config in DATASET_CONFIGS.items():
        print(f"  {name:12s} - {config['description']}")
        print(f"               Size: {config['default_size']}x{config['default_size']}, "
              f"Channels: {config['img_channels']}")
    print()


def main():
    parser = argparse.ArgumentParser(description='Image Generation with GANs')

    # Training settings
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size')
    parser.add_argument('--latent-dim', type=int, default=100, help='Latent dimension')
    parser.add_argument('--lr-g', type=float, default=0.0002, help='Generator learning rate')
    parser.add_argument('--lr-d', type=float, default=0.0002, help='Discriminator learning rate')
    parser.add_argument('--img-size', type=int, default=None, help='Image size (overrides dataset default)')

    # Loss settings
    parser.add_argument('--loss-type', type=str, default='wgan-gp',
                        choices=['bce', 'wgan-gp'], help='Loss function type')
    parser.add_argument('--lambda-gp', type=float, default=10.0, help='Gradient penalty weight')
    parser.add_argument('--n-critic', type=int, default=5, help='Critic iterations per G update')

    # Dataset
    parser.add_argument('--dataset', type=str, default='mnist',
                        choices=['mnist', 'fashion', 'cifar10', 'celeba', 'stl10', 'flowers'],
                        help='Dataset to use')
    parser.add_argument('--list-datasets', action='store_true', help='List available datasets')

    # Hardware
    parser.add_argument('--use-amp', action='store_true', default=False,
                        help='Use mixed precision training (not recommended for WGAN-GP)')
    parser.add_argument('--num-workers', type=int, default=4, help='DataLoader workers')

    # Output
    parser.add_argument('--results-dir', type=str, default='results', help='Results directory')
    parser.add_argument('--save-every', type=int, default=10, help='Save samples every N epochs')

    # Mode
    parser.add_argument('--quick', action='store_true', help='Quick demo (5 epochs)')
    parser.add_argument('--optimize', action='store_true', help='Run Optuna optimization')
    parser.add_argument('--n-trials', type=int, default=20, help='Optuna trials')

    args = parser.parse_args()

    # List datasets and exit
    if args.list_datasets:
        list_datasets()
        return

    # Quick mode adjustments
    if args.quick:
        args.epochs = 5
        args.save_every = 1
        print("Quick mode: 5 epochs")

    # Auto-disable AMP for WGAN-GP (gradient penalty doesn't work well with mixed precision)
    if args.loss_type == 'wgan-gp' and args.use_amp:
        print("Note: Disabling AMP for WGAN-GP (gradient penalty incompatible)")
        args.use_amp = False

    # Run
    if args.optimize:
        optimize_hyperparameters(args)
    else:
        train_gan(args)


if __name__ == '__main__':
    main()
