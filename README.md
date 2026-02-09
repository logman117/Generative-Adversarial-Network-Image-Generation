# Image Generation with Generative Adversarial Networks (GANs)

A complete implementation of DCGAN and WGAN-GP for image generation, supporting multiple datasets including CelebA faces, CIFAR-10, STL-10, and more.

## Features

- **DCGAN Architecture**: Deep Convolutional GAN with ConvTranspose2d generator and strided Conv2d discriminator
- **WGAN-GP**: Wasserstein loss with gradient penalty for stable training
- **Multiple Datasets**: MNIST, Fashion-MNIST, CIFAR-10, CelebA (faces), STL-10, Flowers102
- **Evaluation Metrics**: FID score, Inception Score, diversity metrics, discriminator accuracy
- **Visualization**: Image grids, training curves, latent space interpolation
- **Bayesian Optimization**: Optuna hyperparameter tuning
- **109 Tests**: TDD approach with comprehensive test coverage

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Quick demo on MNIST (5 epochs)
python main.py --quick

# Train on CelebA faces (64x64)
python main.py --dataset celeba --epochs 50

# Train on CIFAR-10 (32x32 RGB)
python main.py --dataset cifar10 --epochs 50

# List available datasets
python main.py --list-datasets
```

## Available Datasets

| Dataset | Size | Channels | Images | Description |
|---------|------|----------|--------|-------------|
| `mnist` | 28x28 | 1 (grayscale) | 60,000 | Handwritten digits |
| `fashion` | 28x28 | 1 (grayscale) | 60,000 | Fashion items (clothes, shoes, bags) |
| `cifar10` | 32x32 | 3 (RGB) | 60,000 | Natural images (10 classes) |
| `celeba` | 64x64 | 3 (RGB) | 202,599 | Celebrity faces - **Industry standard** |
| `stl10` | 64x64 | 3 (RGB) | 100,000 | Natural images (unlabeled) |
| `flowers` | 64x64 | 3 (RGB) | 8,189 | 102 flower categories |

**Recommended for portfolio**: CelebA or STL-10 for impressive visual results.

## Project Structure

```
Generative-Adversarial-Network-Image-Generation/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── main.py                   # Training script
├── src/
│   ├── models/
│   │   ├── generator.py      # Generator & DCGANGenerator
│   │   └── discriminator.py  # Discriminator & DCGANDiscriminator
│   ├── training/
│   │   ├── trainer.py        # GANTrainer with AMP support
│   │   └── losses.py         # BCE, Wasserstein, gradient penalty
│   ├── evaluation/
│   │   ├── fid.py            # FID score calculation
│   │   └── metrics.py        # IS, diversity, D accuracy
│   └── utils/
│       ├── data.py           # Dataset loaders
│       └── visualization.py  # Image grids, training curves
├── tests/                    # 109 TDD tests
├── data/                     (gitignored, downloaded at runtime)
└── results/                  (gitignored, regenerable via main.py)
```

## Training Options

```bash
# Full training with WGAN-GP (recommended)
python main.py --dataset celeba --epochs 50 --loss-type wgan-gp

# Training with BCE loss
python main.py --dataset mnist --epochs 50 --loss-type bce --use-amp

# Hyperparameter optimization with Optuna
python main.py --dataset cifar10 --optimize --n-trials 20

# Custom settings
python main.py --dataset stl10 --epochs 100 --batch-size 64 \
    --latent-dim 128 --lr-g 0.0001 --lr-d 0.0004
```

## Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset` | mnist | Dataset to train on |
| `--epochs` | 50 | Number of training epochs |
| `--batch-size` | 128 | Batch size |
| `--latent-dim` | 100 | Latent vector dimension |
| `--lr-g` | 0.0002 | Generator learning rate |
| `--lr-d` | 0.0002 | Discriminator learning rate |
| `--loss-type` | wgan-gp | Loss function (bce or wgan-gp) |
| `--lambda-gp` | 10.0 | Gradient penalty coefficient |
| `--n-critic` | 5 | D updates per G update (WGAN) |
| `--use-amp` | False | Mixed precision training |
| `--quick` | False | Quick demo (5 epochs) |
| `--optimize` | False | Run Optuna optimization |

## Architecture

### Generator (DCGANGenerator)
- Input: Latent vector z (default 100-dim)
- Project and reshape to 4x4 feature maps
- Multiple ConvTranspose2d upsampling blocks
- BatchNorm + ReLU activation
- Final Tanh output to [-1, 1]

### Discriminator (DCGANDiscriminator)
- Input: Image (NxCxHxW)
- Strided Conv2d downsampling blocks
- BatchNorm + LeakyReLU (0.2)
- Final linear layer to 1D score

### Loss Functions

**BCE Loss** (Binary Cross-Entropy):
- Real images: D should output 1
- Fake images: D should output 0
- G maximizes D(G(z))

**WGAN-GP** (Wasserstein + Gradient Penalty):
- D minimizes: E[D(fake)] - E[D(real)] + lambda * GP
- G minimizes: -E[D(G(z))]
- GP enforces 1-Lipschitz constraint

## Evaluation Metrics

| Metric | Purpose | Good Value |
|--------|---------|------------|
| **FID Score** | Image quality vs real | Lower is better (<50 good) |
| **Diversity** | Mode collapse detection | >0.3 (0=mode collapse) |
| **D Accuracy** | G/D balance | ~50% (balanced training) |

## Running Tests

```bash
# Run all 109 tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=src --cov-report=html

# Run specific test file
pytest tests/test_generator.py -v
```

## Results

Training on MNIST for 5 epochs (quick demo):
- Diversity Score: 0.52 (good variety)
- D Accuracy: 50% (balanced)
- Recognizable digit generation

For portfolio-quality results, train for 50+ epochs on CelebA or STL-10.

## Hardware Requirements

- **GPU**: NVIDIA GPU with 8GB+ VRAM recommended
- **CUDA**: 12.8+ for RTX 5090 FE/Blackwell architecture
- **RAM**: 16GB+ for larger datasets (CelebA)

### RTX 5090 FE Setup (Blackwell Architecture)
```bash
# Install PyTorch nightly with CUDA 12.8 support
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
```

Note: WGAN-GP gradient penalty is incompatible with mixed precision training. The script automatically disables AMP when using WGAN-GP.

## Development Philosophy

### Test-Driven Development (TDD)
- 109 tests written before implementation
- Tests cover architecture, losses, training, evaluation, and overfitting detection

### Overfitting Prevention
- **Diversity metrics**: Detect mode collapse
- **D accuracy monitoring**: Ensure G/D balance (40-60%)
- **FID generalization gap**: Compare train vs test FID
- **Multi-seed stability**: Consistent performance across seeds

### Bayesian Optimization
- Optuna for hyperparameter search
- Optimizes: latent_dim, learning rates, loss type, GP strength, critic iterations
- Objective: Maximize diversity * (1 - |D_accuracy - 0.5|)

## Skills Demonstrated

- **Deep Learning**: GAN architectures, adversarial training
- **PyTorch**: Custom nn.Module, DataLoader optimization
- **Computer Vision**: Image generation, FID/IS metrics
- **Software Engineering**: TDD, modular design, comprehensive testing
- **MLOps**: Hyperparameter optimization, experiment tracking
- **GPU Computing**: Mixed precision training (where applicable)

## References

- [DCGAN Paper](https://arxiv.org/abs/1511.06434) - Radford et al., 2015
- [WGAN Paper](https://arxiv.org/abs/1701.07875) - Arjovsky et al., 2017
- [WGAN-GP Paper](https://arxiv.org/abs/1704.00028) - Gulrajani et al., 2017
- [FID Score](https://arxiv.org/abs/1706.08500) - Heusel et al., 2017

## Current Results (CIFAR-10, 50 epochs)

### What Works Well
- **Training stability**: WGAN-GP prevents mode collapse, loss curves show healthy convergence
- **Semantic learning**: Generated images show recognizable shapes (vehicles, animals, objects)
- **Diversity**: No mode collapse - generator produces varied outputs
- **Latent interpolation**: Smooth transitions between generated samples

### Limitations (Honest Assessment)
- **Image sharpness**: 32x32 outputs appear grainy/blurry
- **Fine details**: Edges and textures not fully resolved
- **This is expected**: DCGAN (2015) architecture at low resolution has inherent limits

### Why This Happens
| Factor | Impact |
|--------|--------|
| **32x32 resolution** | Very few pixels to encode detail |
| **CIFAR-10 diversity** | 10 classes = generator must learn planes, cars, cats, dogs, etc. simultaneously |
| **DCGAN architecture** | Designed in 2015, lacks modern techniques |

The generated images are **~80% there** - you can see what they're trying to be, but they lack the crispness of modern generators.

## Future Improvements (Roadmap)

If returning to improve image quality, here's the prioritized path:

### Tier 1: Quick Wins (1-2 hours)
- [ ] **Spectral Normalization**: Add `torch.nn.utils.spectral_norm` to discriminator layers - stabilizes training, 10-15% sharper outputs
- [ ] **Increase training**: 100-200 epochs (diminishing returns, but may help)
- [ ] **TTUR**: Two Time-scale Update Rule - different learning rates for G/D

### Tier 2: Architecture Upgrades (1-2 days)
- [ ] **Self-Attention GAN (SAGAN)**: Add attention layers for global coherence
- [ ] **Progressive Growing**: Start at 4x4, progressively grow to target resolution
- [ ] **Residual blocks**: Replace ConvTranspose2d with upsampling + conv

### Tier 3: Modern Architectures (1+ week)
- [ ] **StyleGAN2**: State-of-the-art for image generation (~2000 lines of complex code)
- [ ] **Diffusion Models**: Currently outperforming GANs on image quality (DDPM, Stable Diffusion concepts)

### Alternative: Simpler Dataset
- Train on **single-class** data (just faces, just flowers) for dramatically better results
- CelebA faces would produce much sharper outputs than 10-class CIFAR-10

## What This Project Demonstrates

Despite image quality limitations, this project showcases:

1. **GAN Theory Understanding**: Adversarial training dynamics, mode collapse, training stability
2. **WGAN-GP Implementation**: Gradient penalty for 1-Lipschitz constraint
3. **Software Engineering**: 109 TDD tests, modular architecture, clean code
4. **Evaluation Rigor**: FID score, diversity metrics, discriminator accuracy monitoring
5. **Honest Self-Assessment**: Understanding architectural limitations (this section!)

## Status

**COMPLETE** - 109 tests passing. Ready for portfolio use.

The MNIST/Fashion-MNIST results produce cleaner outputs due to simpler data. CIFAR-10 demonstrates RGB/multi-class capability with expected DCGAN limitations documented above.
