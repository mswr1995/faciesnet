"""
Focal Loss implementation for geological classification with severe class imbalance.

Focal loss addresses class imbalance by down-weighting easy examples and focusing
on hard negatives, which is crucial for geological facies with extreme imbalance.

Reference: Lin et al. "Focal Loss for Dense Object Detection" (2017)
"""

import numpy as np
import pandas as pd
import json
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, classification_report
import xgboost as xgb
from sklearn.base import clone

from .config import Config


class FocalLossClassifier:
    """
    XGBoost classifier with Focal Loss for geological class imbalance.
    
    Focal Loss formula: FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)
    Where:
    - p_t: probability of true class
    - α_t: class weight (inverse frequency)
    - γ: focusing parameter (higher γ focuses more on hard examples)
    """
    
    def __init__(self, config: Config, alpha: float = 0.25, gamma: float = 2.0):
        """
        Initialize Focal Loss classifier.
        
        Args:
            config: FaciesNet configuration
            alpha: Weighting factor for rare classes [0.1, 1.0]
            gamma: Focusing parameter [0.5, 5.0], higher = focus on hard examples
        """
        self.config = config
        self.alpha = alpha
        self.gamma = gamma
        
        # Core components
        self.scaler = StandardScaler()
        self.ensemble_models = []
        self.feature_names = []
        self.is_trained = False
        self.class_weights = {}
        
        # XGBoost base classifier with conservative settings for geology
        self.base_params = {
            'objective': 'multi:softprob',  # For probability outputs
            'num_class': config.N_CLASSES,
            'max_depth': 3,  # Reduced from 4 to prevent overfitting
            'learning_rate': 0.05, # Slower learning
            'subsample': 0.7, # More randomness
            'colsample_bytree': 0.7, # More randomness
            'min_child_weight': 5, # Require more samples per leaf
            'reg_alpha': 1.0, # L1 regularization
            'reg_lambda': 5.0, # L2 regularization
            'random_state': config.RANDOM_STATE,
            'verbosity': 0,
            'n_estimators': 200 # More trees for slower learning rate
        }
        
    def _calculate_focal_weights(self, class_counts: Dict[int, int]) -> Dict[int, float]:
        """
        Calculate class weights for focal loss using inverse frequency.
        
        Args:
            class_counts: Dictionary of {class_id: sample_count}
            
        Returns:
            Dictionary of {class_id: weight}
        """
        total_samples = sum(class_counts.values())
        n_classes = len(class_counts)
        
        weights = {}
        for class_id, count in class_counts.items():
            # Inverse frequency weighting
            weights[class_id] = total_samples / (n_classes * count)
        
        # Normalize so majority class has weight 1.0
        majority_class = max(class_counts.keys(), key=lambda x: class_counts[x])
        normalization_factor = weights[majority_class]
        
        normalized_weights = {}
        for class_id, weight in weights.items():
            normalized_weights[class_id] = weight / normalization_factor
            
        return normalized_weights
    
    def _focal_loss_objective(self, y_pred: np.ndarray, y_true: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Custom focal loss objective for XGBoost.
        
        Args:
            y_pred: Predicted probabilities (flattened)
            y_true: True labels
            
        Returns:
            Gradient and hessian for XGBoost
        """
        # Reshape predictions to (n_samples, n_classes)
        n_samples = len(y_true.get_label())
        n_classes = self.config.N_CLASSES
        y_pred = y_pred.reshape((n_samples, n_classes))
        
        # Convert labels to one-hot encoding
        y_true_labels = y_true.get_label().astype(int)
        y_true_onehot = np.eye(n_classes)[y_true_labels]
        
        # Add small epsilon to prevent log(0)
        epsilon = 1e-8
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        
        # Calculate focal loss components
        gradients = np.zeros_like(y_pred)
        hessians = np.zeros_like(y_pred)
        
        for i in range(n_samples):
            true_class = y_true_labels[i]
            
            for j in range(n_classes):
                p_j = y_pred[i, j]
                
                if j == true_class:
                    # True class: Focal loss gradient = -α(1-p)^γ * (γp*log(p) + p - 1) / p
                    alpha_t = self.class_weights.get(j, 1.0) * self.alpha
                    pt = p_j
                    
                    # Focal loss gradient and hessian
                    focal_factor = alpha_t * ((1 - pt) ** self.gamma)
                    grad = -focal_factor * (self.gamma * np.log(pt + epsilon) * (1 - pt) + pt - 1) / (pt + epsilon)
                    hess = focal_factor * (self.gamma * (self.gamma + 1) * (1 - pt) - 1) / ((pt + epsilon) ** 2)
                else:
                    # False class: penalize false positives
                    alpha_t = self.class_weights.get(true_class, 1.0) * self.alpha
                    
                    # Gradient pushes probability down for wrong classes
                    grad = p_j
                    hess = 2 * p_j * (1 - p_j)
                
                gradients[i, j] = grad
                hessians[i, j] = max(hess, epsilon)  # Ensure positive hessian
        
        return gradients.flatten(), hessians.flatten()
    
    def prepare_training_data(self, coco_files: List[Path], augment: bool = False) -> Tuple[List[Dict], np.ndarray]:
        """
        Prepare training data from COCO annotation files.
        Uses the same approach as XGBoost classifier for consistency.
        
        Args:
            coco_files: List of paths to COCO JSON files
            augment: Whether to apply data augmentation (rotation/flipping)
            
        Returns:
            Feature dictionaries and labels
        """
        all_features = []
        all_labels = []
        
        for coco_file in coco_files:
            print(f"Processing {coco_file.name}...")
            
            # Load COCO data
            with open(coco_file, 'r') as f:
                coco_data = json.load(f)
            
            # Extract features using the same method as XGBoost classifier
            features, labels = self._extract_features_from_coco(coco_data, augment=augment)
            all_features.extend(features)
            all_labels.extend(labels)
        
        return all_features, np.array(all_labels)
    
    def _extract_features_from_coco(self, coco_data: Dict, augment: bool = False) -> Tuple[List[Dict], List[int]]:
        """
        Extract features from COCO format data.
        Same method as XGBoost classifier for consistency.
        """
        import cv2
        from .features import FeatureExtractor
        from .augmentation import GeologicalAugmentor
        from pathlib import Path
        
        extractor = FeatureExtractor()
        augmentor = GeologicalAugmentor() if augment else None
        features = []
        labels = []
        
        # Create image lookup
        image_lookup = {img['id']: img for img in coco_data['images']}
        
        # Process each annotation
        for ann in coco_data.get('annotations', []):
            try:
                # Get image info
                image_info = image_lookup.get(ann['image_id'])
                if image_info is None:
                    continue
                
                # Load image from disk
                image_path = self.config.RAW_DATA_DIR / image_info['file_name']
                image = cv2.imread(str(image_path))
                if image is None:
                    continue
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                # Convert segmentation to mask
                segmentation = ann['segmentation']
                if isinstance(segmentation, list) and len(segmentation) > 0:
                    height = image_info['height']
                    width = image_info['width']
                    
                    # Create mask from segmentation
                    mask = self._segmentation_to_mask(segmentation, height, width)
                    
                    if mask is not None and np.sum(mask) > 0:
                        if augment and augmentor:
                            # Determine augmentation strategy based on class
                            # 0: Broken ooid (Rare) -> Intense
                            # 1: Intraclast (Rare) -> Heavy
                            # 2: Ooid (Minority) -> Medium
                            # 3: Peloid (Majority) -> None
                            
                            category_id = ann['category_id'] - 1
                            strategy = None
                            
                            if category_id == 0: # Broken ooid
                                strategy = 'intense'
                            elif category_id == 1: # Intraclast
                                strategy = 'heavy'
                            elif category_id == 2: # Ooid
                                strategy = 'medium'
                            elif category_id == 3: # Peloid
                                strategy = None # No augmentation for majority
                            
                            if strategy:
                                # Augment data
                                aug_features = augmentor.augment_features(extractor, image, mask, strategy=strategy)
                                for feat in aug_features:
                                    features.append(feat)
                                    labels.append(category_id)
                            else:
                                # Majority class - just original
                                feature_dict = extractor.extract_mask_features(image, mask)
                                if feature_dict:
                                    features.append(feature_dict)
                                    labels.append(category_id)
                        else:
                            # Extract features from mask (corrected method name and parameters)
                            feature_dict = extractor.extract_mask_features(image, mask)
                            
                            if feature_dict:  # Only add if features extracted successfully
                                features.append(feature_dict)
                                labels.append(ann['category_id'] - 1)  # 0-based indexing
                            
            except Exception as e:
                print(f"Error processing annotation {ann.get('id', 'unknown')}: {e}")
                continue
        
        return features, labels
    
    def _segmentation_to_mask(self, segmentation: List, height: int, width: int) -> np.ndarray:
        """
        Convert COCO segmentation to binary mask.
        """
        try:
            from pycocotools import mask as coco_mask
            
            if isinstance(segmentation[0], list):
                # Polygon format
                rles = coco_mask.frPyObjects(segmentation, height, width)
                rle = coco_mask.merge(rles)
            else:
                # RLE format
                rle = {
                    'counts': segmentation,
                    'size': [height, width]
                }
            
            binary_mask = coco_mask.decode(rle)
            return binary_mask.astype(np.uint8)
            
        except Exception as e:
            print(f"Error converting segmentation to mask: {e}")
            return None
    
    def train(self, X: List[Dict], y: np.ndarray) -> Dict[str, float]:
        """
        Train focal loss classifier with ensemble approach.
        
        Args:
            X: List of feature dictionaries
            y: Target labels
            
        Returns:
            Training metrics
        """
        print("🔥 TRAINING FOCAL LOSS CLASSIFIER")
        print("=" * 50)
        print(f"Alpha (class weighting): {self.alpha}")
        print(f"Gamma (focusing parameter): {self.gamma}")
        
        # Convert feature dictionaries to array
        if len(X) > 0 and isinstance(X[0], dict):
            feature_df = pd.DataFrame(X)
            X_array = feature_df.values
            self.feature_names = feature_df.columns.tolist()
        else:
            raise ValueError("Expected list of feature dictionaries")
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X_array)
        
        # Calculate class distribution and weights
        unique_classes, class_counts = np.unique(y, return_counts=True)
        class_count_dict = dict(zip(unique_classes, class_counts))
        print(f"Class distribution: {class_count_dict}")
        
        self.class_weights = self._calculate_focal_weights(class_count_dict)
        print(f"Focal loss weights: {self.class_weights}")
        
        # Stratified Group K-Fold for geological data
        n_splits = 5
        group_kfold = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, 
                                         random_state=self.config.RANDOM_STATE)
        
        # Create dummy groups (image-based grouping would be ideal)
        groups = np.arange(len(y)) // 50  # Rough grouping
        
        cv_scores = []
        
        print(f"\\nTraining with {n_splits}-fold cross-validation...")
        
        for fold_idx, (train_idx, val_idx) in enumerate(group_kfold.split(X_scaled, y, groups)):
            print(f"Fold {fold_idx + 1}/{n_splits}")
            
            X_train_fold = X_scaled[train_idx]
            y_train_fold = y[train_idx]
            X_val_fold = X_scaled[val_idx]
            y_val_fold = y[val_idx]
            
            # Create XGBoost datasets
            dtrain = xgb.DMatrix(X_train_fold, label=y_train_fold)
            dval = xgb.DMatrix(X_val_fold, label=y_val_fold)
            
            # Train with custom focal loss objective
            model = xgb.train(
                params=self.base_params,
                dtrain=dtrain,
                num_boost_round=200,
                obj=self._focal_loss_objective,  # Custom focal loss
                evals=[(dval, 'val')],
                early_stopping_rounds=20,
                verbose_eval=False
            )
            
            # Validate
            val_pred = model.predict(dval)
            val_labels = np.argmax(val_pred, axis=1)
            fold_score = balanced_accuracy_score(y_val_fold, val_labels)
            cv_scores.append(fold_score)
            
            print(f"  Fold {fold_idx + 1} balanced accuracy: {fold_score:.4f}")
            
            # Store model
            self.ensemble_models.append(model)
        
        # Calculate final metrics
        mean_cv = np.mean(cv_scores)
        std_cv = np.std(cv_scores)
        
        print(f"\\n🎯 FOCAL LOSS TRAINING COMPLETE")
        print(f"Mean CV balanced accuracy: {mean_cv:.4f} ± {std_cv:.4f}")
        
        self.is_trained = True
        
        return {
            'cv_mean': mean_cv,
            'cv_std': std_cv,
            'cv_scores': cv_scores,
            'n_models': len(self.ensemble_models),
            'alpha': self.alpha,
            'gamma': self.gamma
        }
    
    def predict_proba(self, X: List[Dict]) -> np.ndarray:
        """
        Predict class probabilities using ensemble averaging.
        
        Args:
            X: Feature dictionaries
            
        Returns:
            Class probabilities
        """
        if not self.is_trained:
            raise ValueError("Model must be trained first!")
        
        # Convert features to array
        if isinstance(X[0], dict):
            feature_df = pd.DataFrame(X)
            X_array = feature_df.values
        else:
            X_array = X
        
        # Scale features
        X_scaled = self.scaler.transform(X_array)
        
        # Ensemble prediction
        all_probas = []
        for model in self.ensemble_models:
            dtest = xgb.DMatrix(X_scaled)
            probas = model.predict(dtest)
            all_probas.append(probas)
        
        # Average ensemble predictions
        mean_probas = np.mean(all_probas, axis=0)
        
        return mean_probas
    
    def predict(self, X: List[Dict]) -> np.ndarray:
        """
        Make class predictions.
        
        Args:
            X: Feature dictionaries
            
        Returns:
            Predicted class labels
        """
        probas = self.predict_proba(X)
        return np.argmax(probas, axis=1)
    
    def evaluate(self, X_test: List[Dict], y_test: np.ndarray) -> Dict:
        """
        Evaluate the focal loss classifier.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Evaluation metrics
        """
        predictions = self.predict(X_test)
        probabilities = self.predict_proba(X_test)
        
        # Calculate metrics
        balanced_acc = balanced_accuracy_score(y_test, predictions)
        
        # Get labels that are actually present in the test set
        present_labels = sorted(set(y_test) | set(predictions))
        report = classification_report(y_test, predictions, 
                                     labels=present_labels,
                                     target_names=[self.config.CLASS_NAMES[i] for i in present_labels],
                                     output_dict=True,
                                     zero_division=0)
        
        return {
            'balanced_accuracy': balanced_acc,
            'classification_report': report,
            'predictions': predictions,
            'probabilities': probabilities
        }
    
    def save(self, filepath: Path) -> None:
        """Save the trained focal loss classifier."""
        if not self.is_trained:
            raise ValueError("Cannot save untrained model!")
        
        model_data = {
            'ensemble_models': self.ensemble_models,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'class_weights': self.class_weights,
            'alpha': self.alpha,
            'gamma': self.gamma,
            'config': self.config,
            'is_trained': self.is_trained
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"✅ Focal loss classifier saved to {filepath}")
    
    def load(self, filepath: Path) -> None:
        """Load a trained focal loss classifier."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.ensemble_models = model_data['ensemble_models']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        self.class_weights = model_data['class_weights']
        self.alpha = model_data['alpha']
        self.gamma = model_data['gamma']
        self.is_trained = model_data['is_trained']
        
        print(f"✅ Loaded focal loss classifier from {filepath}")