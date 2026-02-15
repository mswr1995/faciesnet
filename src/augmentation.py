"""
Data augmentation module for geological facies classification.
Crucial for small datasets (18 images) to prevent overfitting.
"""
import numpy as np
import cv2
from typing import List, Tuple, Dict
import random

class GeologicalAugmentor:
    """
    Augments geological grain images and masks.
    Since grains are rotation-invariant, we can use aggressive geometric transformations.
    """
    
    def __init__(self, flip: bool = True):
        self.flip = flip

    def augment(self, image: np.ndarray, mask: np.ndarray, strategy: str = 'standard') -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate augmented versions of an image and mask.
        
        Args:
            image: RGB image crop of the grain
            mask: Binary mask of the grain
            strategy: 
                'standard': 90, 180, 270 deg rotations (4x with original, 8x with flips)
                'medium': 45 deg steps (8x rotations, 16x with flips)
                'heavy': 20 deg steps (18x rotations, 36x with flips)
                'intense': 10 deg steps (36x rotations, 72x with flips)
            
        Returns:
            List of (augmented_image, augmented_mask) tuples
        """
        augmented_data = []
        
        # Determine rotation angles based on strategy
        if strategy == 'standard':
            angles = [90, 180, 270]
        elif strategy == 'medium':
            angles = list(range(45, 360, 45))
        elif strategy == 'heavy':
            angles = list(range(20, 360, 20))
        elif strategy == 'intense':
            angles = list(range(10, 360, 10))
        else:
            angles = [] # No rotation augmentation
            
        # 1. Original
        augmented_data.append((image, mask))
        
        # 2. Rotations
        for angle in angles:
            aug_img = self._rotate_image(image, angle)
            aug_mask = self._rotate_image(mask, angle)
            augmented_data.append((aug_img, aug_mask))
            
        # 3. Flips (applied to original and rotated)
        if self.flip:
            current_items = list(augmented_data) # Copy current list
            for img, msk in current_items:
                # Horizontal flip
                h_flip_img = cv2.flip(img, 1)
                h_flip_mask = cv2.flip(msk, 1)
                augmented_data.append((h_flip_img, h_flip_mask))
                
                # Vertical flip is redundant if we have 180 deg rotation + h_flip?
                # Actually: 180 rot = v_flip + h_flip. 
                # So if we have full rotations, v_flip might be redundant.
                # But for 'standard' (90, 180, 270), h_flip covers the reflection group.
                # Let's keep it simple and just do H-flip.
                # V-flip is just H-flip + 180 rotation.
                pass
                
        return augmented_data

    def _rotate_image(self, image, angle):
        """Rotate image by a specific angle."""
        if angle == 0: return image
        if angle == 90: return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        if angle == 180: return cv2.rotate(image, cv2.ROTATE_180)
        if angle == 270: return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        
        # Arbitrary rotation
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        
        # Calculate rotation matrix
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Perform rotation
        # Use BORDER_CONSTANT (0) for padding
        result = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return result

    def augment_features(self, feature_extractor, image: np.ndarray, mask: np.ndarray, strategy: str = 'standard') -> List[Dict]:
        """
        Directly extract features from augmented versions.
        """
        augmented_pairs = self.augment(image, mask, strategy)
        augmented_features = []
        
        for aug_img, aug_mask in augmented_pairs:
            try:
                feats = feature_extractor.extract_mask_features(aug_img, aug_mask)
                augmented_features.append(feats)
            except Exception as e:
                # print(f"Augmentation feature extraction failed: {e}")
                continue
                
        return augmented_features
