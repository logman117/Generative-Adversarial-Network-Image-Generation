"""Data loading utilities for GAN training."""
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from typing import Optional


def get_mnist_dataloader(
    batch_size: int = 64,
    train: bool = True,
    num_workers: int = 0,
    data_dir: str = './data',
    augment: bool = False
) -> DataLoader:
    """Create MNIST dataloader with normalization to [-1, 1].

    Args:
        batch_size: Batch size
        train: Use training or test set
        num_workers: Number of data loading workers
        data_dir: Directory to download/load data
        augment: Apply data augmentation

    Returns:
        DataLoader for MNIST
    """
    transform_list = []

    if augment and train:
        transform_list.extend([
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
        ])

    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])  # Normalize to [-1, 1]
    ])

    transform = transforms.Compose(transform_list)

    dataset = datasets.MNIST(
        root=data_dir,
        train=train,
        download=True,
        transform=transform
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=train  # Drop incomplete batches during training
    )

    return dataloader


def get_fashion_mnist_dataloader(
    batch_size: int = 64,
    train: bool = True,
    num_workers: int = 0,
    data_dir: str = './data',
    augment: bool = False
) -> DataLoader:
    """Create Fashion-MNIST dataloader with normalization to [-1, 1].

    Args:
        batch_size: Batch size
        train: Use training or test set
        num_workers: Number of data loading workers
        data_dir: Directory to download/load data
        augment: Apply data augmentation

    Returns:
        DataLoader for Fashion-MNIST
    """
    transform_list = []

    if augment and train:
        transform_list.extend([
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
        ])

    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    transform = transforms.Compose(transform_list)

    dataset = datasets.FashionMNIST(
        root=data_dir,
        train=train,
        download=True,
        transform=transform
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=train
    )

    return dataloader


def get_cifar10_dataloader(
    batch_size: int = 64,
    train: bool = True,
    num_workers: int = 0,
    data_dir: str = './data',
    augment: bool = False
) -> DataLoader:
    """Create CIFAR-10 dataloader with normalization to [-1, 1].

    Args:
        batch_size: Batch size
        train: Use training or test set
        num_workers: Number of data loading workers
        data_dir: Directory to download/load data
        augment: Apply data augmentation

    Returns:
        DataLoader for CIFAR-10
    """
    transform_list = []

    if augment and train:
        transform_list.extend([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
        ])

    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    transform = transforms.Compose(transform_list)

    dataset = datasets.CIFAR10(
        root=data_dir,
        train=train,
        download=True,
        transform=transform
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=train
    )

    return dataloader


def get_celeba_dataloader(
    batch_size: int = 64,
    img_size: int = 64,
    num_workers: int = 4,
    data_dir: str = './data',
    augment: bool = True
) -> DataLoader:
    """Create CelebA dataloader with normalization to [-1, 1].

    CelebA is the industry standard for face generation GANs.
    Downloads ~1.4GB of celebrity face images (202,599 images).

    Args:
        batch_size: Batch size
        img_size: Output image size (64 or 128 recommended)
        num_workers: Number of data loading workers
        data_dir: Directory to download/load data
        augment: Apply data augmentation (horizontal flip)

    Returns:
        DataLoader for CelebA
    """
    transform_list = [
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
    ]

    if augment:
        transform_list.append(transforms.RandomHorizontalFlip())

    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    transform = transforms.Compose(transform_list)

    dataset = datasets.CelebA(
        root=data_dir,
        split='train',
        download=True,
        transform=transform
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True
    )

    return dataloader


def get_lsun_dataloader(
    batch_size: int = 64,
    img_size: int = 64,
    category: str = 'bedroom',
    num_workers: int = 4,
    data_dir: str = './data'
) -> DataLoader:
    """Create LSUN dataloader with normalization to [-1, 1].

    LSUN contains millions of images in various categories.
    Popular for high-quality GAN training.

    Note: LSUN requires manual download from http://lsun.cs.princeton.edu

    Args:
        batch_size: Batch size
        img_size: Output image size
        category: LSUN category ('bedroom', 'church_outdoor', etc.)
        num_workers: Number of data loading workers
        data_dir: Directory containing LSUN data

    Returns:
        DataLoader for LSUN
    """
    transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    dataset = datasets.LSUN(
        root=data_dir,
        classes=[f'{category}_train'],
        transform=transform
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True
    )

    return dataloader


def get_flowers102_dataloader(
    batch_size: int = 64,
    img_size: int = 64,
    train: bool = True,
    num_workers: int = 4,
    data_dir: str = './data'
) -> DataLoader:
    """Create Flowers102 dataloader with normalization to [-1, 1].

    102 flower categories with 8,189 images total.
    Good for demonstrating GAN on natural images.

    Args:
        batch_size: Batch size
        img_size: Output image size
        train: Use training or test set
        num_workers: Number of data loading workers
        data_dir: Directory to download/load data

    Returns:
        DataLoader for Flowers102
    """
    transform = transforms.Compose([
        transforms.Resize(int(img_size * 1.15)),
        transforms.CenterCrop(img_size),
        transforms.RandomHorizontalFlip() if train else transforms.Lambda(lambda x: x),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    split = 'train' if train else 'test'

    dataset = datasets.Flowers102(
        root=data_dir,
        split=split,
        download=True,
        transform=transform
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=train
    )

    return dataloader


def get_stl10_dataloader(
    batch_size: int = 64,
    img_size: int = 64,
    split: str = 'unlabeled',
    num_workers: int = 4,
    data_dir: str = './data'
) -> DataLoader:
    """Create STL-10 dataloader with normalization to [-1, 1].

    STL-10 has 100,000 unlabeled 96x96 images - great for unsupervised GAN training.
    Higher resolution than CIFAR-10.

    Args:
        batch_size: Batch size
        img_size: Output image size
        split: 'train', 'test', or 'unlabeled' (100K images)
        num_workers: Number of data loading workers
        data_dir: Directory to download/load data

    Returns:
        DataLoader for STL-10
    """
    transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    dataset = datasets.STL10(
        root=data_dir,
        split=split,
        download=True,
        transform=transform
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True
    )

    return dataloader


# Dataset configuration helper
DATASET_CONFIGS = {
    'mnist': {
        'loader': get_mnist_dataloader,
        'img_channels': 1,
        'default_size': 28,
        'description': 'Handwritten digits (28x28 grayscale)'
    },
    'fashion': {
        'loader': get_fashion_mnist_dataloader,
        'img_channels': 1,
        'default_size': 28,
        'description': 'Fashion items (28x28 grayscale)'
    },
    'cifar10': {
        'loader': get_cifar10_dataloader,
        'img_channels': 3,
        'default_size': 32,
        'description': 'Natural images (32x32 RGB)'
    },
    'celeba': {
        'loader': get_celeba_dataloader,
        'img_channels': 3,
        'default_size': 64,
        'description': 'Celebrity faces (64x64 RGB) - Industry standard'
    },
    'flowers': {
        'loader': get_flowers102_dataloader,
        'img_channels': 3,
        'default_size': 64,
        'description': 'Flower images (64x64 RGB)'
    },
    'stl10': {
        'loader': get_stl10_dataloader,
        'img_channels': 3,
        'default_size': 64,
        'description': 'Natural images (64x64 RGB, 100K unlabeled)'
    }
}


def get_dataloader(
    dataset_name: str,
    batch_size: int = 64,
    img_size: int = None,
    num_workers: int = 4,
    data_dir: str = './data',
    **kwargs
) -> DataLoader:
    """Universal dataloader factory.

    Args:
        dataset_name: One of 'mnist', 'fashion', 'cifar10', 'celeba', 'flowers', 'stl10'
        batch_size: Batch size
        img_size: Image size (uses default if None)
        num_workers: Number of workers
        data_dir: Data directory
        **kwargs: Additional arguments for specific loaders

    Returns:
        DataLoader for the specified dataset
    """
    if dataset_name not in DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(DATASET_CONFIGS.keys())}")

    config = DATASET_CONFIGS[dataset_name]
    loader_fn = config['loader']

    # Build arguments
    loader_kwargs = {
        'batch_size': batch_size,
        'num_workers': num_workers,
        'data_dir': data_dir,
    }

    # Add img_size for datasets that support it
    if dataset_name in ['celeba', 'flowers', 'stl10', 'lsun']:
        loader_kwargs['img_size'] = img_size or config['default_size']

    # Add train argument for datasets that support it
    if dataset_name in ['mnist', 'fashion', 'cifar10', 'flowers']:
        loader_kwargs['train'] = kwargs.get('train', True)

    # Add augment for datasets that support it
    if dataset_name in ['mnist', 'fashion', 'cifar10', 'celeba']:
        loader_kwargs['augment'] = kwargs.get('augment', True)

    # STL10 specific
    if dataset_name == 'stl10':
        loader_kwargs['split'] = kwargs.get('split', 'unlabeled')

    return loader_fn(**loader_kwargs)
