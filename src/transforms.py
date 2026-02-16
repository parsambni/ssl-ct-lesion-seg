"""
Transforms: weak and strong augmentations for semi-supervised learning.
"""
import os
# Try to use headless backend for OpenCV if needed
try:
    import cv2
except ImportError:
    cv2 = None

import numpy as np
from typing import Tuple
from scipy import ndimage
from PIL import Image


class WeakAugmentation:
    """Weak augmentations: light transforms suitable for consistency loss."""
    
    def __init__(self, patch_size: Tuple[int, int] = (256, 256)):
        self.patch_size = patch_size
    
    def __call__(self, img: np.ndarray) -> np.ndarray:
        """
        Apply weak augmentation.
        
        Args:
            img: Image of shape (1, H, W)
            
        Returns:
            Augmented image of same shape
        """
        # Light horizontal flip
        if np.random.rand() < 0.5:
            img = np.flip(img, axis=2)  # Flip along width
        
        # Light vertical flip
        if np.random.rand() < 0.5:
            img = np.flip(img, axis=1)  # Flip along height
        
        # Small rotation (±15 degrees) using scipy
        if np.random.rand() < 0.5:
            angle = np.random.uniform(-15, 15)
            img[0] = ndimage.rotate(img[0], angle, order=1, reshape=False)
        
        return img.copy()


class StrongAugmentation:
    """Strong augmentations: aggressive transforms for pseudo-label training."""
    
    def __init__(self, patch_size: Tuple[int, int] = (256, 256)):
        self.patch_size = patch_size
    
    def __call__(self, img: np.ndarray, strength: float = 1.0) -> np.ndarray:
        """
        Apply strong augmentation.
        
        Args:
            img: Image of shape (1, H, W)
            strength: Augmentation strength in [0, 1], scales all transform parameters
            
        Returns:
            Augmented image of same shape
        """
        img = img.copy()
        H, W = img.shape[1], img.shape[2]
        
        # Strong rotation (±30 degrees scaled by strength)
        if np.random.rand() < (0.8 * strength):
            angle = np.random.uniform(-30, 30) * strength
            img[0] = ndimage.rotate(img[0], angle, order=1, reshape=False)
        
        # Elastic deformation (alpha scaled by strength)
        if np.random.rand() < (0.5 * strength):
            img = self._elastic_deform(img, alpha=30 * strength, sigma=5)
        
        # Gaussian blur using scipy (sigma scaled by strength)
        if np.random.rand() < (0.5 * strength):
            sigma = np.random.choice([0.5, 1.0]) * strength
            img[0] = ndimage.gaussian_filter(img[0], sigma=sigma)
        
        # Intensity variation (scaled by strength)
        if np.random.rand() < (0.5 * strength):
            intensity_range = 0.3 * strength  # 0.7-1.3 at full strength
            intensity_factor = np.random.uniform(1.0 - intensity_range, 1.0 + intensity_range)
            img = np.clip(img * intensity_factor, 0, 1)
        
        # Horizontal and vertical flips
        if np.random.rand() < 0.5:
            img = np.flip(img, axis=2)
        if np.random.rand() < 0.5:
            img = np.flip(img, axis=1)
        
        return img.copy()
    
    def _elastic_deform(self, img: np.ndarray, alpha: float = 30, sigma: float = 5) -> np.ndarray:
        """Apply elastic deformation using scipy."""
        H, W = img.shape[1], img.shape[2]
        
        # Generate random displacement fields
        dx = np.random.randn(H, W) * sigma
        dy = np.random.randn(H, W) * sigma
        
        # Smooth displacement using Gaussian filter
        dx = ndimage.gaussian_filter(dx.astype(np.float32), sigma=sigma)
        dy = ndimage.gaussian_filter(dy.astype(np.float32), sigma=sigma)
        
        # Scale by alpha
        dx = dx * alpha / (sigma ** 2 + 1e-8)
        dy = dy * alpha / (sigma ** 2 + 1e-8)
        
        # Create meshgrid and apply displacement
        x, y = np.meshgrid(np.arange(W), np.arange(H))
        x_new = np.clip(x + dx, 0, W - 1).astype(np.float64)
        y_new = np.clip(y + dy, 0, H - 1).astype(np.float64)
        
        # Remap using scipy map_coordinates
        # map_coordinates expects coordinates as list [indices_dim0, indices_dim1]
        img[0] = ndimage.map_coordinates(img[0], [y_new, x_new], order=1, mode='constant', cval=0.0)
        
        return img


class AdaptiveAugmentation:
    """
    Adaptive augmentation with confidence-based strength adjustment.
    
    Applies stronger augmentation to low-confidence samples.
    """
    
    def __init__(
        self, 
        patch_size: Tuple[int, int] = (256, 256),
        min_strength: float = 0.3,
        max_strength: float = 1.0
    ):
        """
        Args:
            patch_size: Patch size for cropping
            min_strength: Minimum augmentation strength (high confidence)
            max_strength: Maximum augmentation strength (low confidence)
        """
        self.patch_size = patch_size
        self.min_strength = min_strength
        self.max_strength = max_strength
        self.strong_aug = StrongAugmentation(patch_size)
    
    def __call__(self, img: np.ndarray, confidence: float = None) -> np.ndarray:
        """
        Apply adaptive augmentation.
        
        Args:
            img: Image of shape (1, H, W)
            confidence: Teacher confidence in [0, 1]. If None, uses max_strength
            
        Returns:
            Augmented image of same shape
        """
        # Compute strength based on confidence
        if confidence is None:
            strength = self.max_strength
        else:
            # Invert confidence: low confidence → high strength
            inverse_confidence = 1.0 - confidence
            strength = self.min_strength + inverse_confidence * (self.max_strength - self.min_strength)
        
        # Apply strong augmentation with computed strength
        return self.strong_aug(img, strength=strength)


class TargetedBoundaryAugmentation:
    """
    Reliability-aware targeted augmentation focused on tumor boundaries.
    
    Uses reliability scores (from teacher entropy/confidence) to:
    1. Gate augmentation strength at boundary regions
    2. Apply more aggressive augmentation in uncertain boundary regions
    """
    
    def __init__(self, patch_size: Tuple[int, int] = (256, 256)):
        self.patch_size = patch_size
    
    def __call__(
        self,
        img: np.ndarray,
        label: np.ndarray,
        reliability_map: np.ndarray,
        augmentation_strength: float = 0.8
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply targeted boundary augmentation.
        
        Args:
            img: Image of shape (1, H, W)
            label: Label of shape (H, W)
            reliability_map: Reliability scores in [0, 1] of shape (H, W)
            augmentation_strength: Scale factor for augmentation strength [0, 1]
            
        Returns:
            (aug_img, aug_label) tuple
        """
        img = img.copy()
        label = label.copy()
        
        # Find boundary regions (where label changes)
        boundary_map = self._compute_boundary(label)
        
        # Combine boundary and reliability: augment uncertain boundary regions more
        augmentation_mask = boundary_map * (1.0 - reliability_map)
        augmentation_mask = augmentation_mask / (augmentation_mask.max() + 1e-8)
        
        # Apply spatially-varying augmentation
        aug_img, aug_label = self._apply_spatial_augmentation(
            img, label, augmentation_mask, augmentation_strength
        )
        
        return aug_img, aug_label
    
    def _compute_boundary(self, label: np.ndarray) -> np.ndarray:
        """
        Compute boundary map (distance from label boundary).
        
        Args:
            label: Label mask (H, W)
            
        Returns:
            Boundary map (H, W) where 1 = boundary, 0 = interior
        """
        # Use binary dilation and erosion to find boundary
        from scipy.ndimage import binary_dilation, binary_erosion
        
        label_binary = label > 0
        
        dilated = binary_dilation(label_binary, iterations=2)
        eroded = binary_erosion(label_binary, iterations=2)
        
        boundary = (dilated ^ eroded).astype(np.float32)  # XOR for boundary
        return np.clip(boundary, 0, 1)
    
    def _apply_spatial_augmentation(
        self,
        img: np.ndarray,
        label: np.ndarray,
        strength_map: np.ndarray,
        max_strength: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply augmentation with spatially-varying strength.
        
        Args:
            img: Image (1, H, W)
            label: Label (H, W)
            strength_map: Local augmentation strength (H, W)
            max_strength: Maximum strength factor
            
        Returns:
            (aug_img, aug_label) tuple
        """
        H, W = img.shape[1], img.shape[2]
        
        # Rotation (only in high-strength regions) using scipy
        if np.random.rand() < (0.5 * max_strength):
            angle = np.random.uniform(-15, 15) * max_strength
            img[0] = ndimage.rotate(img[0], angle, order=1, reshape=False)
            label = ndimage.rotate(label.astype(np.float32), angle, order=1, reshape=False)
        
        # Intensity: spatial variation based on strength_map
        if np.random.rand() < (0.5 * max_strength):
            intensity_factor = 1.0 + np.random.uniform(-0.2, 0.2) * max_strength
            # Apply scaling weighted by strength_map
            local_scale = 1.0 + strength_map * (intensity_factor - 1.0)
            img[0] = img[0] * local_scale
            img[0] = np.clip(img[0], 0, 1)
        
        return img, label


class RandomCrop:
    """Random crop to patch size."""
    
    def __init__(self, patch_size: Tuple[int, int] = (256, 256)):
        self.patch_size = patch_size
    
    def __call__(self, img: np.ndarray, label: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        """Random crop both image and label."""
        # Make sure patch is not larger than image
        H, W = img.shape[1], img.shape[2]
        pH, pW = self.patch_size
        
        if H <= pH and W <= pW:
            return img, label
        
        # Random offsets
        h_offset = np.random.randint(0, max(1, H - pH + 1))
        w_offset = np.random.randint(0, max(1, W - pW + 1))
        
        img_crop = img[:, h_offset:h_offset + pH, w_offset:w_offset + pW]
        
        if label is not None:
            label_crop = label[h_offset:h_offset + pH, w_offset:w_offset + pW]
            return img_crop, label_crop
        
        return img_crop, None
