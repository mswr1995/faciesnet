"""
Hybrid CNN + Geological Features Classifier.
Extends the proven XGBoost system with deep learning features.
"""
import json
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import cv2
from PIL import Image

# Deep learning imports
try:
    import torch
    import torch.nn as nn
    import torchvision.models as models
    import torchvision.transforms as transforms
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("⚠️  PyTorch not available. CNN features disabled.")

from .xgb_classifier import XGBoostGeologyClassifier
from .config import Config


class HybridGeologyClassifier(XGBoostGeologyClassifier):
    """
    Hybrid classifier combining CNN features with geological features.
    Extends XGBoostGeologyClassifier for backward compatibility.
    """
    
    def __init__(self, config: Config, use_cnn: bool = True):
        """
        Initialize hybrid classifier.
        
        Args:
            config: Configuration object
            use_cnn: Whether to use CNN features (falls back to geological only if False)
        """
        super().__init__(config)
        
        self.use_cnn = use_cnn and TORCH_AVAILABLE
        if self.use_cnn:
            print("🧠 Initializing CNN feature extractor...")
            self._initialize_cnn()
        else:
            print("📊 Using geological features only (original system)")
    
    def _initialize_cnn(self):
        """Initialize pre-trained CNN for feature extraction."""
        if not TORCH_AVAILABLE:
            self.use_cnn = False
            return
            
        # Use ResNet50 pre-trained on ImageNet
        self.cnn_model = models.resnet50(pretrained=True)
        
        # Remove final classification layer (we only want features)
        self.cnn_model = nn.Sequential(*list(self.cnn_model.children())[:-1])
        
        # Set to evaluation mode
        self.cnn_model.eval()
        
        # Image preprocessing pipeline
        self.cnn_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),  # ResNet50 input size
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])  # ImageNet normalization
        ])
        
        # Move to GPU if available
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.cnn_model.to(self.device)
        
        print(f"✅ CNN initialized on {self.device}")
    
    def _extract_cnn_features(self, image: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        """
        Extract CNN features from masked image region.
        
        Args:
            image: RGB image (H, W, 3)
            mask: Binary mask (H, W)
            
        Returns:
            Dictionary of CNN features
        """
        if not self.use_cnn:
            return {}
        
        try:
            # Apply mask to image
            masked_image = image.copy()
            masked_image[mask == 0] = 0  # Zero out background
            
            # Get bounding box of mask region
            coords = np.where(mask > 0)
            if len(coords[0]) == 0:
                # Empty mask - return zero features
                return {f'cnn_feat_{i}': 0.0 for i in range(2048)}
            
            y_min, y_max = coords[0].min(), coords[0].max()
            x_min, x_max = coords[1].min(), coords[1].max()
            
            # Crop to bounding box
            cropped_image = masked_image[y_min:y_max+1, x_min:x_max+1]
            
            # Handle edge cases
            if cropped_image.shape[0] == 0 or cropped_image.shape[1] == 0:
                return {f'cnn_feat_{i}': 0.0 for i in range(2048)}
            
            # Preprocess for CNN
            if len(cropped_image.shape) == 3:
                # Convert BGR to RGB if needed
                if cropped_image.shape[2] == 3:
                    cropped_image = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB)
            else:
                # Convert grayscale to RGB
                cropped_image = cv2.cvtColor(cropped_image, cv2.COLOR_GRAY2RGB)
            
            # Apply transforms
            input_tensor = self.cnn_transform(cropped_image).unsqueeze(0)
            input_tensor = input_tensor.to(self.device)
            
            # Extract features
            with torch.no_grad():
                features = self.cnn_model(input_tensor)
                features = features.squeeze().cpu().numpy()
            
            # Apply scaling to make CNN features more compatible with geological features
            # ResNet50 features are typically in range [0, ~6], but geological features are much larger
            # Scale CNN features to have similar magnitude as geological features
            features = features * 50.0  # Increased scaling for better balance
            
            # Convert to dictionary
            cnn_features = {f'cnn_feat_{i}': float(features[i]) for i in range(len(features))}
            
            return cnn_features
            
        except Exception as e:
            print(f"⚠️  CNN feature extraction failed: {e}")
            # Return zero features as fallback (scaled to match)
            return {f'cnn_feat_{i}': 0.0 for i in range(2048)}
    
    def _extract_features_from_coco(self, coco_data: Dict) -> Tuple[List[Dict], List[int]]:
        """
        Extract features from COCO format data.
        Extends parent method to include CNN features.
        """
        import cv2
        from PIL import Image
        
        features = []
        labels = []
        
        # Create image lookup
        image_lookup = {img['id']: img for img in coco_data['images']}
        
        total_annotations = len(coco_data['annotations'])
        print(f"Extracting hybrid features from {total_annotations} annotations...")
        
        for idx, annotation in enumerate(coco_data['annotations']):
            try:
                # Progress indicator
                if idx % 100 == 0:
                    progress = (idx / total_annotations) * 100
                    print(f"Progress: {progress:.1f}% ({idx}/{total_annotations})")
                
                image_info = image_lookup[annotation['image_id']]
                image_path = self.config.RAW_DATA_DIR / image_info['file_name']
                
                # Load image
                image = cv2.imread(str(image_path))
                if image is None:
                    continue
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                # Create mask from segmentation
                mask = self._segmentation_to_mask(
                    annotation['segmentation'], 
                    image_info['height'], 
                    image_info['width']
                )
                
                # Extract geological features (your proven 65 features)
                geological_features = self.feature_extractor.extract_mask_features(image, mask)
                
                # Extract CNN features if enabled
                if self.use_cnn:
                    cnn_features = self._extract_cnn_features(image, mask)
                    
                    # Apply feature weighting: geological features are more important
                    # Scale down CNN features to prevent them from dominating
                    cnn_scaled = {k: v * 0.1 for k, v in cnn_features.items()}  # 10x reduction
                    
                    # Combine features with geological features taking priority
                    combined_features = {**geological_features, **cnn_scaled}
                else:
                    combined_features = geological_features
                
                features.append(combined_features)
                labels.append(annotation['category_id'] - 1)  # Convert to 0-based indexing
                
            except Exception as e:
                print(f"Error processing annotation {annotation['id']}: {e}")
                continue
        
        feature_count = len(features[0]) if features else 0
        print(f"✅ Extracted {len(features)} samples with {feature_count} features each")
        if self.use_cnn:
            print(f"   - Geological features: 65")
            print(f"   - CNN features: {feature_count - 65}")
        else:
            print(f"   - Geological features only: {feature_count}")
        
        return features, labels
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get aggregated feature importance from ensemble models."""
        if not self.is_trained or self.feature_names is None:
            return {}
        
        # Aggregate feature importances across ensemble
        all_importances = np.array([model.feature_importances_ for model in self.ensemble_models])
        avg_importances = np.mean(all_importances, axis=0)
        
        importance_dict = dict(zip(self.feature_names, avg_importances))
        
        # Separate geological vs CNN features for analysis
        geological_importance = {k: v for k, v in importance_dict.items() if not k.startswith('cnn_feat_')}
        cnn_importance = {k: v for k, v in importance_dict.items() if k.startswith('cnn_feat_')}
        
        if self.use_cnn and cnn_importance:
            # Add summary statistics
            total_geo_importance = sum(geological_importance.values())
            total_cnn_importance = sum(cnn_importance.values())
            
            print(f"\n📊 Feature Importance Analysis:")
            print(f"   Geological features: {total_geo_importance:.3f} total importance")
            print(f"   CNN features: {total_cnn_importance:.3f} total importance")
            print(f"   CNN contribution: {total_cnn_importance/(total_geo_importance+total_cnn_importance)*100:.1f}%")
        
        return importance_dict
    
    def save(self, filepath: Path) -> None:
        """Save trained hybrid classifier to file."""
        if not self.is_trained:
            raise ValueError("Cannot save untrained classifier")
        
        model_data = {
            'ensemble_models': self.ensemble_models,
            'n_ensembles': self.n_ensembles,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'optimal_thresholds': getattr(self, 'optimal_thresholds', None),
            'use_cnn': self.use_cnn,
            'config': {
                'n_estimators': self.config.XGB_N_ESTIMATORS,
                'max_depth': self.config.XGB_MAX_DEPTH,
                'learning_rate': self.config.XGB_LEARNING_RATE,
                'random_state': self.config.RANDOM_STATE
            }
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        system_type = "Hybrid CNN+Geological" if self.use_cnn else "Geological-only"
        print(f"💾 Saved {system_type} classifier to {filepath}")
    
    def load(self, filepath: Path) -> None:
        """Load trained hybrid classifier from file."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.ensemble_models = model_data['ensemble_models']
        self.n_ensembles = model_data['n_ensembles']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        self.optimal_thresholds = model_data.get('optimal_thresholds', None)
        
        # Handle backward compatibility
        saved_use_cnn = model_data.get('use_cnn', False)
        
        if saved_use_cnn and not self.use_cnn:
            print("⚠️  Model was trained with CNN features but CNN is disabled")
            print("   Loading will work but performance may differ")
        elif not saved_use_cnn and self.use_cnn:
            print("ℹ️  Model was trained without CNN features")
            self.use_cnn = False
        
        self.is_trained = True
        
        system_type = "Hybrid CNN+Geological" if saved_use_cnn else "Geological-only"
        print(f"📂 Loaded {system_type} classifier from {filepath}")


def install_pytorch_if_missing():
    """Helper function to install PyTorch if missing."""
    if not TORCH_AVAILABLE:
        print("🔧 PyTorch not found. To enable CNN features, install with:")
        print("   pip install torch torchvision")
        print("   or")  
        print("   conda install pytorch torchvision -c pytorch")
        return False
    return True