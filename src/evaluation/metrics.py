"""Additional evaluation metrics for GANs."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple
from torchvision.models import inception_v3, Inception_V3_Weights


class InceptionScore:
    """Calculate Inception Score for generated images.

    IS = exp(E[KL(p(y|x) || p(y))])

    High IS = generated images are both:
    - Distinctive (low entropy per-image class distribution)
    - Diverse (high entropy marginal class distribution)

    Args:
        device: Device to compute on
        resize: Whether to resize images to 299x299
    """

    def __init__(
        self,
        device: torch.device = None,
        resize: bool = True
    ):
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = device
        self.resize = resize

        # Load Inception (with classification head for IS)
        self.inception = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
        self.inception.eval()
        self.inception.to(device)

        for param in self.inception.parameters():
            param.requires_grad = False

    def _preprocess(self, images: torch.Tensor) -> torch.Tensor:
        """Preprocess images for Inception."""
        if images.shape[1] == 1:
            images = images.repeat(1, 3, 1, 1)

        if self.resize and (images.shape[2] != 299 or images.shape[3] != 299):
            images = F.interpolate(images, size=(299, 299), mode='bilinear', align_corners=False)

        images = (images + 1) / 2
        mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
        images = (images - mean) / std

        return images

    @torch.no_grad()
    def calculate(
        self,
        images: torch.Tensor,
        batch_size: int = 64,
        splits: int = 10
    ) -> Tuple[float, float]:
        """Calculate Inception Score.

        Args:
            images: Generated images (N, C, H, W)
            batch_size: Batch size for processing
            splits: Number of splits for mean/std calculation

        Returns:
            Tuple of (mean IS, std IS)
        """
        images = images.to(self.device)
        n_images = len(images)

        # Get predictions
        preds = []
        for i in range(0, n_images, batch_size):
            batch = images[i:i+batch_size]
            batch = self._preprocess(batch)

            logits = self.inception(batch)
            probs = F.softmax(logits, dim=1)
            preds.append(probs.cpu().numpy())

        preds = np.concatenate(preds, axis=0)

        # Calculate IS for each split
        scores = []
        split_size = n_images // splits

        for i in range(splits):
            part = preds[i * split_size:(i + 1) * split_size]
            py = np.mean(part, axis=0)

            # KL divergence
            kl_div = part * (np.log(part + 1e-10) - np.log(py + 1e-10))
            kl_div = np.mean(np.sum(kl_div, axis=1))

            scores.append(np.exp(kl_div))

        return float(np.mean(scores)), float(np.std(scores))


def compute_diversity(
    images: torch.Tensor,
    n_samples: int = None
) -> float:
    """Compute diversity score for generated images.

    Measures average pairwise distance between images.
    Low diversity = mode collapse.

    Args:
        images: Generated images (N, C, H, W)
        n_samples: Number of samples to use (default: all)

    Returns:
        Diversity score (0 = no diversity, 1 = high diversity)
    """
    if n_samples is not None and len(images) > n_samples:
        indices = torch.randperm(len(images))[:n_samples]
        images = images[indices]

    # Flatten images
    flat = images.view(len(images), -1)

    # Compute pairwise distances
    # Use cosine distance for efficiency
    normalized = F.normalize(flat, p=2, dim=1)
    similarity = torch.mm(normalized, normalized.t())

    # Get upper triangle (excluding diagonal)
    n = len(images)
    mask = torch.triu(torch.ones(n, n, device=images.device), diagonal=1).bool()
    similarities = similarity[mask]

    # Convert similarity to distance
    distances = 1 - similarities

    # Average distance normalized to [0, 1]
    diversity = distances.mean().item()

    return diversity


def discriminator_accuracy(
    discriminator: nn.Module,
    real_images: torch.Tensor,
    fake_images: torch.Tensor,
    threshold: float = 0.5
) -> float:
    """Calculate discriminator classification accuracy.

    At equilibrium, D should be ~50% accurate (can't distinguish real from fake).

    Args:
        discriminator: Discriminator network
        real_images: Real images
        fake_images: Generated/fake images
        threshold: Classification threshold

    Returns:
        Accuracy (0 to 1)
    """
    discriminator.eval()
    device = next(discriminator.parameters()).device

    real_images = real_images.to(device)
    fake_images = fake_images.to(device)

    with torch.no_grad():
        real_scores = torch.sigmoid(discriminator(real_images))
        fake_scores = torch.sigmoid(discriminator(fake_images))

    # Real should be classified as > threshold
    real_correct = (real_scores > threshold).float().mean().item()

    # Fake should be classified as < threshold
    fake_correct = (fake_scores < threshold).float().mean().item()

    # Overall accuracy
    accuracy = (real_correct + fake_correct) / 2

    return accuracy
