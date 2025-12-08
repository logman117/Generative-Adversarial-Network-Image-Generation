"""FID (Frechet Inception Distance) Score calculation."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy import linalg
from typing import Optional
from torchvision.models import inception_v3, Inception_V3_Weights


class FIDCalculator:
    """Calculate FID score between real and generated images.

    FID measures the similarity between two image distributions using
    features extracted from a pre-trained Inception v3 network.

    Lower FID = more similar distributions = better generation quality.

    Args:
        device: Device to compute on
        resize: Whether to resize images to 299x299 for Inception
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

        # Load pre-trained Inception v3
        self.inception = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)

        # Remove final classification layer to get features
        self.inception.fc = nn.Identity()
        self.inception.eval()
        self.inception.to(device)

        # Freeze parameters
        for param in self.inception.parameters():
            param.requires_grad = False

    def _preprocess(self, images: torch.Tensor) -> torch.Tensor:
        """Preprocess images for Inception.

        Args:
            images: Input images (N, C, H, W)

        Returns:
            Preprocessed images ready for Inception
        """
        # Handle grayscale -> RGB
        if images.shape[1] == 1:
            images = images.repeat(1, 3, 1, 1)

        # Resize to 299x299 if needed
        if self.resize and (images.shape[2] != 299 or images.shape[3] != 299):
            images = F.interpolate(images, size=(299, 299), mode='bilinear', align_corners=False)

        # Normalize to ImageNet stats (Inception expects these)
        # Input should be in [-1, 1] from generator, convert to [0, 1] first
        images = (images + 1) / 2  # [-1, 1] -> [0, 1]

        # ImageNet normalization
        mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
        images = (images - mean) / std

        return images

    @torch.no_grad()
    def get_activations(
        self,
        images: torch.Tensor,
        batch_size: int = 64
    ) -> np.ndarray:
        """Extract Inception features from images.

        Args:
            images: Input images (N, C, H, W)
            batch_size: Batch size for processing

        Returns:
            Feature activations of shape (N, 2048)
        """
        images = images.to(self.device)
        n_images = len(images)
        activations = []

        for i in range(0, n_images, batch_size):
            batch = images[i:i+batch_size]
            batch = self._preprocess(batch)

            # Forward through Inception
            features = self.inception(batch)
            activations.append(features.cpu().numpy())

        return np.concatenate(activations, axis=0)

    def calculate_statistics(self, activations: np.ndarray):
        """Calculate mean and covariance of activations.

        Args:
            activations: Feature activations (N, 2048)

        Returns:
            Tuple of (mean, covariance)
        """
        mu = np.mean(activations, axis=0)
        sigma = np.cov(activations, rowvar=False)
        return mu, sigma

    def calculate_fid(
        self,
        real_images: torch.Tensor,
        fake_images: torch.Tensor
    ) -> float:
        """Calculate FID between real and generated images.

        Args:
            real_images: Real images tensor
            fake_images: Generated images tensor

        Returns:
            FID score (lower is better)
        """
        # Get activations
        real_activations = self.get_activations(real_images)
        fake_activations = self.get_activations(fake_images)

        # Calculate statistics
        mu_real, sigma_real = self.calculate_statistics(real_activations)
        mu_fake, sigma_fake = self.calculate_statistics(fake_activations)

        # Calculate FID
        return self._calculate_frechet_distance(mu_real, sigma_real, mu_fake, sigma_fake)

    @staticmethod
    def _calculate_frechet_distance(
        mu1: np.ndarray,
        sigma1: np.ndarray,
        mu2: np.ndarray,
        sigma2: np.ndarray,
        eps: float = 1e-6
    ) -> float:
        """Calculate Frechet distance between two Gaussians.

        FID = ||mu1 - mu2||^2 + Tr(sigma1 + sigma2 - 2*sqrt(sigma1*sigma2))

        Args:
            mu1, sigma1: Mean and covariance of first distribution
            mu2, sigma2: Mean and covariance of second distribution
            eps: Small constant for numerical stability

        Returns:
            Frechet distance
        """
        mu1 = np.atleast_1d(mu1)
        mu2 = np.atleast_1d(mu2)
        sigma1 = np.atleast_2d(sigma1)
        sigma2 = np.atleast_2d(sigma2)

        diff = mu1 - mu2

        # Calculate sqrt(sigma1 @ sigma2)
        covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)

        # Handle numerical issues
        if not np.isfinite(covmean).all():
            offset = np.eye(sigma1.shape[0]) * eps
            covmean = linalg.sqrtm((sigma1 + offset) @ (sigma2 + offset))

        # Remove imaginary component (numerical artifact)
        if np.iscomplexobj(covmean):
            if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
                m = np.max(np.abs(covmean.imag))
                raise ValueError(f'Imaginary component {m}')
            covmean = covmean.real

        # Calculate FID
        fid = diff @ diff + np.trace(sigma1 + sigma2 - 2 * covmean)

        return float(fid)


def calculate_fid(
    real_images: torch.Tensor,
    fake_images: torch.Tensor,
    device: torch.device = None
) -> float:
    """Convenience function to calculate FID score.

    Args:
        real_images: Real images tensor
        fake_images: Generated images tensor
        device: Device to compute on

    Returns:
        FID score
    """
    calculator = FIDCalculator(device=device)
    return calculator.calculate_fid(real_images, fake_images)
