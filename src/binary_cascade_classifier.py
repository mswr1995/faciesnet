"""
Binary Cascade Classifier for geological facies with extreme class imbalance.

Two-stage approach:
1. Stage 1: Peloid vs Non-Peloid (binary classification)
2. Stage 2: Non-Peloid -> Ooid/Intraclast/Broken ooid (3-class classification)

This addresses the 86% Peloid dominance by separating it from minorities first.
"""

import numpy as np
import pandas as pd
import json
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
import xgboost as xgb
from sklearn.base import clone

from .config import Config


class BinaryCascadeClassifier:
    """
    Two-stage binary cascade classifier for geological classification.
    
    Stage 1: Peloid (class 3) vs Non-Peloid (classes 0,1,2)
    Stage 2: Among Non-Peloid -> Broken ooid (0), Intraclast (1), Ooid (2)
    """
    
    def __init__(self, config: Config):
        """Initialize the binary cascade classifier."""
        self.config = config
        
        # Stage 1: Peloid vs Non-Peloid
        self.stage1_scaler = StandardScaler()
        self.stage1_models = []  # Ensemble for stage 1
        
        # Stage 2: Non-Peloid classification
        self.stage2_scaler = StandardScaler()
        self.stage2_models = []  # Ensemble for stage 2
        
        self.feature_names = []
        self.is_trained = False
        
        # XGBoost parameters optimized for geological data
        self.xgb_params = {
            'max_depth': 4,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': config.RANDOM_STATE,
            'verbosity': 0
        }
        
        # Class mapping for interpretation
        self.class_names = config.CLASS_NAMES
        
    def prepare_training_data(self, coco_files: List[Path], augment: bool = False) -> Tuple[List[Dict], np.ndarray]:
        """
        Prepare training data from COCO annotation files.
        Same approach as other classifiers for consistency.
        """
        all_features = []
        all_labels = []
        
        for coco_file in coco_files:
            print(f"Processing {coco_file.name}...")
            
            # Load COCO data
            with open(coco_file, 'r') as f:
                coco_data = json.load(f)
            
            # Extract features
            features, labels = self._extract_features_from_coco(coco_data, augment=augment)
            all_features.extend(features)
            all_labels.extend(labels)
        
        return all_features, np.array(all_labels)
    
    def _extract_features_from_coco(self, coco_data: Dict, augment: bool = False) -> Tuple[List[Dict], List[int]]:
        """Extract features from COCO format data."""
        from .features import FeatureExtractor
        from .augmentation import GeologicalAugmentor
        import cv2
        import pycocotools.mask as mask_utils
        
        extractor = FeatureExtractor()
        augmentor = GeologicalAugmentor() if augment else None
        features = []
        labels = []
        
        # Create image lookup
        image_lookup = {img['id']: img for img in coco_data['images']}
        
        for ann in coco_data.get('annotations', []):
            try:
                image_id = ann['image_id']
                image_info = image_lookup.get(image_id)
                
                if image_info is None:
                    continue
                
                # Load image
                image_path = self.config.RAW_DATA_DIR / image_info['file_name']
                image = cv2.imread(str(image_path))
                if image is None:
                    continue
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                segmentation = ann['segmentation']
                height = image_info['height']
                width = image_info['width']
                
                # Convert segmentation to mask
                if isinstance(segmentation, list):
                    # Polygon format
                    from pycocotools.mask import frPyObjects
                    rles = frPyObjects(segmentation, height, width)
                    mask = mask_utils.decode(rles)
                    if len(mask.shape) > 2:
                        mask = mask.sum(axis=2)
                else:
                    # RLE format
                    mask = mask_utils.decode(segmentation)
                
                mask = mask.astype(np.uint8)
                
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
                    # Extract features (original behavior)
                    feature_dict = extractor.extract_mask_features(image, mask)
                    if feature_dict:
                        features.append(feature_dict)
                        labels.append(ann['category_id'] - 1)
                        
            except Exception as e:
                print(f"Error processing annotation {ann.get('id', 'unknown')}: {e}")
                continue
                
        return features, labels
    
    def _segmentation_to_mask(self, segmentation: List, height: int, width: int) -> np.ndarray:
        """Convert COCO segmentation to binary mask."""
        import pycocotools.mask as mask_utils
        
        if isinstance(segmentation, list):
            # Polygon format
            from pycocotools.mask import frPyObjects
            rles = frPyObjects(segmentation, height, width)
            mask = mask_utils.decode(rles)
            if len(mask.shape) > 2:
                mask = mask.sum(axis=2)
        else:
            # RLE format
            mask = mask_utils.decode(segmentation)
        
        return mask.astype(np.uint8)
    
    def train(self, X: List[Dict], y: np.ndarray) -> Dict[str, float]:
        """
        Train the binary cascade classifier.
        
        Args:
            X: List of feature dictionaries
            y: Target labels
            
        Returns:
            Training metrics
        """
    
    def _segmentation_to_mask(self, segmentation: List, height: int, width: int) -> np.ndarray:
        """Convert COCO segmentation to binary mask."""
        try:
            from pycocotools import mask as coco_mask
            
            if isinstance(segmentation[0], list):
                rles = coco_mask.frPyObjects(segmentation, height, width)
                rle = coco_mask.merge(rles)
            else:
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
        Train the two-stage cascade classifier.
        
        Args:
            X: List of feature dictionaries
            y: Target labels (0=Broken ooid, 1=Intraclast, 2=Ooid, 3=Peloid)
            
        Returns:
            Training metrics for both stages
        """
        print("🏗️ TRAINING BINARY CASCADE CLASSIFIER")
        print("=" * 55)
        
        # Convert features to array
        if len(X) > 0 and isinstance(X[0], dict):
            feature_df = pd.DataFrame(X)
            X_array = feature_df.values
            self.feature_names = feature_df.columns.tolist()
        else:
            raise ValueError("Expected list of feature dictionaries")
        
        # Check class distribution
        unique_classes, class_counts = np.unique(y, return_counts=True)
        class_dist = dict(zip(unique_classes, class_counts))
        print(f"Original class distribution: {class_dist}")
        
        # =====================================================
        # STAGE 1: Train Peloid vs Non-Peloid
        # =====================================================
        print(f"\\n🎯 STAGE 1: Peloid vs Non-Peloid Classification")
        print("-" * 45)
        
        # Create binary labels: 0=Non-Peloid, 1=Peloid
        y_stage1 = (y == 3).astype(int)  # 1 if Peloid, 0 if not
        
        stage1_dist = np.bincount(y_stage1)
        print(f"Stage 1 distribution: Non-Peloid={stage1_dist[0]}, Peloid={stage1_dist[1]}")
        
        # Scale features for Stage 1
        X_scaled_stage1 = self.stage1_scaler.fit_transform(X_array)
        
        # Train Stage 1 ensemble
        stage1_metrics = self._train_stage1_ensemble(X_scaled_stage1, y_stage1)
        
        # =====================================================
        # STAGE 2: Train Non-Peloid classification
        # =====================================================
        print(f"\\n🎯 STAGE 2: Non-Peloid Multi-class Classification")
        print("-" * 50)
        
        # Get only Non-Peloid samples for Stage 2
        non_peloid_mask = (y != 3)
        X_stage2 = X_array[non_peloid_mask]
        y_stage2 = y[non_peloid_mask]
        
        if len(X_stage2) == 0:
            raise ValueError("No Non-Peloid samples found for Stage 2!")
        
        # Check Stage 2 distribution
        stage2_unique, stage2_counts = np.unique(y_stage2, return_counts=True)
        stage2_dist = dict(zip(stage2_unique, stage2_counts))
        print(f"Stage 2 distribution: {stage2_dist}")
        
        # Scale features for Stage 2
        X_scaled_stage2 = self.stage2_scaler.fit_transform(X_stage2)
        
        # Train Stage 2 ensemble
        stage2_metrics = self._train_stage2_ensemble(X_scaled_stage2, y_stage2)
        
        # =====================================================
        # Final Results
        # =====================================================
        self.is_trained = True
        
        print(f"\\n✅ CASCADE TRAINING COMPLETED")
        print("=" * 55)
        print(f"Stage 1 models: {len(self.stage1_models)}")
        print(f"Stage 2 models: {len(self.stage2_models)}")
        print(f"Stage 1 CV accuracy: {stage1_metrics['cv_mean']:.4f} ± {stage1_metrics['cv_std']:.4f}")
        print(f"Stage 2 CV accuracy: {stage2_metrics['cv_mean']:.4f} ± {stage2_metrics['cv_std']:.4f}")
        
        return {
            'stage1_metrics': stage1_metrics,
            'stage2_metrics': stage2_metrics,
            'stage1_models': len(self.stage1_models),
            'stage2_models': len(self.stage2_models)
        }
    
    def _train_stage1_ensemble(self, X_scaled: np.ndarray, y_binary: np.ndarray) -> Dict:
        """Train Stage 1: Peloid vs Non-Peloid ensemble."""
        
        # 5-fold cross-validation
        n_splits = 5
        kfold = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, 
                                   random_state=self.config.RANDOM_STATE)
        
        # Create dummy groups for CV
        groups = np.arange(len(y_binary)) // 50
        
        cv_scores = []
        n_ensemble = 8  # Smaller ensemble for binary classification
        
        # Train ensemble
        for ensemble_idx in range(n_ensemble):
            print(f"  Training Stage 1 model {ensemble_idx + 1}/{n_ensemble}")
            
            # Set random seed for reproducibility
            np.random.seed(self.config.RANDOM_STATE + ensemble_idx)
            
            # Create balanced subset for this model
            peloid_indices = np.where(y_binary == 1)[0]
            non_peloid_indices = np.where(y_binary == 0)[0]
            
            # Balance: use all peloids (minority), undersample non-peloids (majority)
            n_peloid = len(peloid_indices)
            
            if len(non_peloid_indices) > n_peloid:
                # Undersample non-peloids to match peloids
                selected_non_peloid = np.random.choice(non_peloid_indices, size=n_peloid, replace=False)
                balanced_indices = np.concatenate([peloid_indices, selected_non_peloid])
            else:
                # Use all data if non-peloids are fewer
                balanced_indices = np.concatenate([peloid_indices, non_peloid_indices])
            
            X_balanced = X_scaled[balanced_indices]
            y_balanced = y_binary[balanced_indices]
            
            # Train XGBoost binary classifier
            # Create params with unique random state for ensemble diversity
            params = self.xgb_params.copy()
            params['random_state'] = self.config.RANDOM_STATE + ensemble_idx
            
            model = xgb.XGBClassifier(
                objective='binary:logistic',
                **params,
                n_estimators=150
            )
            
            model.fit(X_balanced, y_balanced)
            self.stage1_models.append(model)
        
        # Cross-validation evaluation
        for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(X_scaled, y_binary, groups)):
            X_train_fold = X_scaled[train_idx]
            y_train_fold = y_binary[train_idx]
            X_val_fold = X_scaled[val_idx]
            y_val_fold = y_binary[val_idx]
            
            # Train fold model
            params = self.xgb_params.copy()
            params['random_state'] = self.config.RANDOM_STATE + 1000 + fold_idx
            
            fold_model = xgb.XGBClassifier(
                objective='binary:logistic',
                **params,
                n_estimators=150
            )
            
            fold_model.fit(X_train_fold, y_train_fold)
            
            # Validate
            fold_pred = fold_model.predict(X_val_fold)
            fold_score = balanced_accuracy_score(y_val_fold, fold_pred)
            cv_scores.append(fold_score)
        
        cv_mean = np.mean(cv_scores)
        cv_std = np.std(cv_scores)
        
        print(f"  Stage 1 CV: {cv_mean:.4f} ± {cv_std:.4f}")
        
        return {
            'cv_mean': cv_mean,
            'cv_std': cv_std,
            'cv_scores': cv_scores
        }
    
    def _train_stage2_ensemble(self, X_scaled: np.ndarray, y_multi: np.ndarray) -> Dict:
        """Train Stage 2: Non-Peloid multi-class ensemble."""
        
        # Check if we have all minority classes
        unique_stage2 = np.unique(y_multi)
        print(f"  Stage 2 classes present: {unique_stage2}")
        
        # Remap labels to be contiguous [0, 1, 2, ...]
        label_map = {label: idx for idx, label in enumerate(unique_stage2)}
        y_multi_encoded = np.array([label_map[label] for label in y_multi])
        
        # Store mapping for prediction
        self.stage2_label_map = label_map
        self.stage2_inverse_map = {idx: label for label, idx in label_map.items()}
        
        print(f"  Label mapping: {label_map}")
        
        # 5-fold cross-validation
        n_splits = 5
        kfold = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, 
                                   random_state=self.config.RANDOM_STATE)
        
        # Create dummy groups
        groups = np.arange(len(y_multi)) // 20  # Smaller groups for smaller dataset
        
        cv_scores = []
        n_ensemble = 6  # Smaller ensemble for limited data
        
        # Train ensemble
        for ensemble_idx in range(n_ensemble):
            print(f"  Training Stage 2 model {ensemble_idx + 1}/{n_ensemble}")
            
            # Set random seed for reproducibility
            np.random.seed(self.config.RANDOM_STATE + 2000 + ensemble_idx)
            
            # For Stage 2, use all available data (it's already much smaller)
            # Create params with unique random state for ensemble diversity
            params = self.xgb_params.copy()
            params['random_state'] = self.config.RANDOM_STATE + 2000 + ensemble_idx
            
            model = xgb.XGBClassifier(
                objective='multi:softprob',
                num_class=len(unique_stage2),
                **params,
                n_estimators=100  # Smaller trees for limited data
            )
            
            model.fit(X_scaled, y_multi_encoded)
            self.stage2_models.append(model)
        
        # Cross-validation evaluation
        try:
            for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(X_scaled, y_multi_encoded, groups)):
                X_train_fold = X_scaled[train_idx]
                y_train_fold = y_multi_encoded[train_idx]
                X_val_fold = X_scaled[val_idx]
                y_val_fold = y_multi_encoded[val_idx]
                
                # Only proceed if we have samples in validation
                if len(y_val_fold) == 0:
                    continue
                
                # Train fold model
                params = self.xgb_params.copy()
                params['random_state'] = self.config.RANDOM_STATE + 3000 + fold_idx
                
                fold_model = xgb.XGBClassifier(
                    objective='multi:softprob',
                    num_class=len(unique_stage2),
                    **params,
                    n_estimators=100
                )
                
                fold_model.fit(X_train_fold, y_train_fold)
                
                # Validate
                fold_pred = fold_model.predict(X_val_fold)
                fold_score = balanced_accuracy_score(y_val_fold, fold_pred)
                cv_scores.append(fold_score)
                
        except ValueError as e:
            print(f"  CV warning for Stage 2: {e}")
            # Use simple holdout if stratified CV fails
            from sklearn.model_selection import train_test_split
            np.random.seed(self.config.RANDOM_STATE)  # Ensure reproducibility
            X_train, X_val, y_train, y_val = train_test_split(
                X_scaled, y_multi_encoded, test_size=0.2, stratify=y_multi_encoded, 
                random_state=self.config.RANDOM_STATE
            )
            
            holdout_model = xgb.XGBClassifier(
                objective='multi:softprob',
                num_class=len(unique_stage2),
                **self.xgb_params,
                n_estimators=100
            )
            holdout_model.fit(X_train, y_train)
            holdout_pred = holdout_model.predict(X_val)
            holdout_score = balanced_accuracy_score(y_val, holdout_pred)
            cv_scores = [holdout_score]
        
        cv_mean = np.mean(cv_scores) if cv_scores else 0.5
        cv_std = np.std(cv_scores) if len(cv_scores) > 1 else 0.0
        
        print(f"  Stage 2 CV: {cv_mean:.4f} ± {cv_std:.4f}")
        
        return {
            'cv_mean': cv_mean,
            'cv_std': cv_std,
            'cv_scores': cv_scores
        }
    
    def predict(self, X: List[Dict]) -> np.ndarray:
        """
        Make predictions using the two-stage cascade.
        
        Args:
            X: Feature dictionaries
            
        Returns:
            Predicted class labels in original encoding (0,1,2,3)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained first!")
        
        # Convert features to array
        if isinstance(X[0], dict):
            feature_df = pd.DataFrame(X)
            X_array = feature_df.values
        else:
            X_array = X
        
        n_samples = X_array.shape[0]
        predictions = np.zeros(n_samples, dtype=int)
        
        # =====================================================
        # STAGE 1: Peloid vs Non-Peloid
        # =====================================================
        X_stage1 = self.stage1_scaler.transform(X_array)
        
        # Ensemble prediction for Stage 1
        stage1_probas = []
        for model in self.stage1_models:
            probas = model.predict_proba(X_stage1)
            stage1_probas.append(probas[:, 1])  # Probability of being Peloid
        
        # Average ensemble predictions
        avg_peloid_prob = np.mean(stage1_probas, axis=0)
        peloid_mask = avg_peloid_prob > 0.5  # Simple threshold
        
        # Assign Peloid predictions
        predictions[peloid_mask] = 3  # Peloid class
        
        print(f"Stage 1: {np.sum(peloid_mask)}/{n_samples} classified as Peloid")
        
        # =====================================================
        # STAGE 2: Non-Peloid classification
        # =====================================================
        non_peloid_mask = ~peloid_mask
        
        if np.any(non_peloid_mask):
            X_stage2 = X_array[non_peloid_mask]
            X_stage2_scaled = self.stage2_scaler.transform(X_stage2)
            
            # Ensemble prediction for Stage 2
            stage2_probas = []
            for model in self.stage2_models:
                probas = model.predict_proba(X_stage2_scaled)
                stage2_probas.append(probas)
            
            # Average ensemble predictions
            avg_stage2_probas = np.mean(stage2_probas, axis=0)
            stage2_predictions_encoded = np.argmax(avg_stage2_probas, axis=1)
            
            # Map back to original labels
            stage2_predictions = np.array([self.stage2_inverse_map[pred] 
                                         for pred in stage2_predictions_encoded])
            
            # Assign non-peloid predictions
            predictions[non_peloid_mask] = stage2_predictions
            
            print(f"Stage 2: {len(stage2_predictions)} Non-Peloid samples classified")
        
        return predictions
    
    def predict_proba(self, X: List[Dict]) -> np.ndarray:
        """
        Get prediction probabilities for all classes.
        
        Returns probabilities in original class order: [0,1,2,3]
        """
        if not self.is_trained:
            raise ValueError("Model must be trained first!")
        
        # Convert features to array
        if isinstance(X[0], dict):
            feature_df = pd.DataFrame(X)
            X_array = feature_df.values
        else:
            X_array = X
        
        n_samples = X_array.shape[0]
        all_probas = np.zeros((n_samples, 4))  # 4 classes total
        
        # Stage 1: Get Peloid probabilities
        X_stage1 = self.stage1_scaler.transform(X_array)
        
        stage1_probas = []
        for model in self.stage1_models:
            probas = model.predict_proba(X_stage1)
            stage1_probas.append(probas)
        
        avg_stage1_probas = np.mean(stage1_probas, axis=0)
        peloid_prob = avg_stage1_probas[:, 1]  # Probability of Peloid
        non_peloid_prob = avg_stage1_probas[:, 0]  # Probability of Non-Peloid
        
        # Assign Peloid probabilities
        all_probas[:, 3] = peloid_prob
        
        # Stage 2: Get Non-Peloid class probabilities
        X_stage2_scaled = self.stage2_scaler.transform(X_array)
        
        stage2_probas = []
        for model in self.stage2_models:
            probas = model.predict_proba(X_stage2_scaled)
            # Pad probabilities to ensure consistent shape
            if probas.shape[1] < 3:
                padded_probas = np.zeros((probas.shape[0], 3))
                padded_probas[:, :probas.shape[1]] = probas
                probas = padded_probas
            stage2_probas.append(probas)
        
        avg_stage2_probas = np.mean(stage2_probas, axis=0)
        
        # Distribute Non-Peloid probability among minority classes
        for i in range(3):  # Classes 0, 1, 2
            if i < avg_stage2_probas.shape[1]:
                all_probas[:, i] = non_peloid_prob * avg_stage2_probas[:, i]
        
        # Normalize to ensure probabilities sum to 1
        row_sums = all_probas.sum(axis=1, keepdims=True)
        all_probas = all_probas / np.maximum(row_sums, 1e-8)
        
        return all_probas
    
    def save(self, filepath: Path) -> None:
        """Save the trained cascade classifier."""
        if not self.is_trained:
            raise ValueError("Cannot save untrained model!")
        
        model_data = {
            'stage1_models': self.stage1_models,
            'stage2_models': self.stage2_models,
            'stage1_scaler': self.stage1_scaler,
            'stage2_scaler': self.stage2_scaler,
            'stage2_label_map': getattr(self, 'stage2_label_map', {}),
            'stage2_inverse_map': getattr(self, 'stage2_inverse_map', {}),
            'feature_names': self.feature_names,
            'config': self.config,
            'is_trained': self.is_trained,
            'class_names': self.class_names
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"✅ Binary cascade classifier saved to {filepath}")
    
    def load(self, filepath: Path) -> None:
        """Load a trained cascade classifier."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.stage1_models = model_data['stage1_models']
        self.stage2_models = model_data['stage2_models']
        self.stage1_scaler = model_data['stage1_scaler']
        self.stage2_scaler = model_data['stage2_scaler']
        self.stage2_label_map = model_data.get('stage2_label_map', {})
        self.stage2_inverse_map = model_data.get('stage2_inverse_map', {})
        self.feature_names = model_data['feature_names']
        self.class_names = model_data['class_names']
        self.is_trained = model_data['is_trained']
        
        print(f"✅ Loaded binary cascade classifier from {filepath}")
        print(f"  Stage 1 models: {len(self.stage1_models)}")
        print(f"  Stage 2 models: {len(self.stage2_models)}")