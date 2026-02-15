"""
XGBoost classifier for geological facies classification.
Inherits interface from GeologyClassifier but uses XGBoost internally.
"""
import json
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import StandardScaler
from typing import Dict, List, Tuple, Optional
import xgboost as xgb
from sklearn.base import clone

from .config import Config
from .features import FeatureExtractor


class XGBoostGeologyClassifier:
    """XGBoost classifier for geological facies classification."""
    
    def __init__(self, config: Config):
        self.config = config
        self.feature_extractor = FeatureExtractor(
            lbp_radius=config.LBP_RADIUS,
            lbp_points=config.LBP_POINTS,
            color_bins=config.COLOR_HISTOGRAM_BINS,
            texture_bins=config.TEXTURE_HISTOGRAM_BINS
        )
        
        # Calculate scale_pos_weight for imbalanced classes
        # We'll compute this during training based on actual class distribution
        self.classifier = xgb.XGBClassifier(
            n_estimators=config.XGB_N_ESTIMATORS,
            max_depth=config.XGB_MAX_DEPTH,
            learning_rate=config.XGB_LEARNING_RATE,
            subsample=config.XGB_SUBSAMPLE,
            colsample_bytree=config.XGB_COLSAMPLE_BYTREE,
            reg_alpha=config.XGB_REG_ALPHA,
            reg_lambda=config.XGB_REG_LAMBDA,
            random_state=config.RANDOM_STATE,
            eval_metric='mlogloss',
            n_jobs=-1,
            verbosity=0  # Reduce XGBoost verbosity
        )
        
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_names = None
        
    def prepare_training_data(self, coco_files: List[Path], augment: bool = False) -> Tuple[List[Dict], np.ndarray]:
        """
        Prepare training data from COCO annotation files.
        
        Args:
            coco_files: List of paths to COCO training files
            augment: Whether to apply data augmentation
            
        Returns:
            X: List of feature dictionaries
            y: Target labels
        """
        all_features = []
        all_labels = []
        
        for coco_file in coco_files:
            with open(coco_file, 'r') as f:
                coco_data = json.load(f)
            
            features, labels = self._extract_features_from_coco(coco_data, augment=augment)
            all_features.extend(features)
            all_labels.extend(labels)
        
        # Keep features as a list of dicts so downstream code can convert to DataFrame
        X = all_features
        y = np.array(all_labels)
        
        # Store feature names for later use
        if len(all_features) > 0:
            self.feature_names = list(all_features[0].keys())
        
        return X, y
    
    def _extract_features_from_coco(self, coco_data: Dict, augment: bool = False) -> Tuple[List[Dict], List[int]]:
        """Extract features from COCO format data."""
        import cv2
        from PIL import Image
        from .augmentation import GeologicalAugmentor
        
        features = []
        labels = []
        
        augmentor = GeologicalAugmentor() if augment else None
        
        # Create image lookup
        image_lookup = {img['id']: img for img in coco_data['images']}
        
        for annotation in coco_data['annotations']:
            try:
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
                
                if augment and augmentor:
                    # Determine augmentation strategy based on class
                    # 0: Broken ooid (Rare) -> Intense
                    # 1: Intraclast (Rare) -> Heavy
                    # 2: Ooid (Minority) -> Medium
                    # 3: Peloid (Majority) -> None
                    
                    category_id = annotation['category_id'] - 1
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
                        aug_features = augmentor.augment_features(self.feature_extractor, image, mask, strategy=strategy)
                        for feat in aug_features:
                            features.append(feat)
                            labels.append(category_id)
                    else:
                        # Majority class - just original
                        feature_dict = self.feature_extractor.extract_mask_features(image, mask)
                        if feature_dict:
                            features.append(feature_dict)
                            labels.append(category_id)
                else:
                    # Extract features (original behavior)
                    feature_dict = self.feature_extractor.extract_mask_features(image, mask)
                    features.append(feature_dict)
                    labels.append(annotation['category_id'] - 1)  # Convert to 0-based indexing
                
            except Exception as e:
                print(f"Error processing annotation {annotation['id']}: {e}")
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
    
    def train_cost_sensitive(self, X: List[Dict], y: np.ndarray, weight_strategy: str = "inverse_frequency") -> Dict[str, float]:
        """
        Train XGBoost classifier using cost-sensitive learning with sample weights.
        
        Args:
            X: List of feature dictionaries
            y: Target labels
            weight_strategy: Strategy for calculating class weights
            
        Returns:
            Training metrics
        """
        # Convert feature dictionaries to DataFrame then to array
        if len(X) > 0 and isinstance(X[0], dict):
            feature_df = pd.DataFrame(X)
            X_array = feature_df.values
            self.feature_names = feature_df.columns.tolist()
        else:
            raise ValueError("Expected list of feature dictionaries")
        
        # Scale features for better XGBoost performance
        X_scaled = self.scaler.fit_transform(X_array)
        
        # Get class distribution
        unique_classes, class_counts = np.unique(y, return_counts=True)
        class_count_dict = dict(zip(unique_classes, class_counts))
        print(f"Original class distribution: {class_count_dict}")
        
        # Calculate class weights
        class_weights = self._calculate_class_weights(class_count_dict, weight_strategy)
        print(f"Class weights ({weight_strategy}): {class_weights}")
        
        # Calculate sample weights for each training sample
        sample_weights = np.array([class_weights[label] for label in y])
        
        # Initialize ensemble parameters
        self.n_ensembles = 10
        
        print(f"Training cost-sensitive ensemble of {self.n_ensembles} models on full dataset")
        print(f"Sample weight distribution: min={sample_weights.min():.2f}, max={sample_weights.max():.2f}, mean={sample_weights.mean():.2f}")
        
        # Train ensemble models on full dataset with sample weights
        self.ensemble_models = []
        
        for ensemble_idx in range(self.n_ensembles):
            # Train individual model on full dataset with sample weights
            model = xgb.XGBClassifier(
                n_estimators=self.config.XGB_N_ESTIMATORS,
                max_depth=self.config.XGB_MAX_DEPTH,
                learning_rate=self.config.XGB_LEARNING_RATE,
                subsample=self.config.XGB_SUBSAMPLE,
                colsample_bytree=self.config.XGB_COLSAMPLE_BYTREE,
                reg_alpha=self.config.XGB_REG_ALPHA,
                reg_lambda=self.config.XGB_REG_LAMBDA,
                random_state=self.config.RANDOM_STATE + ensemble_idx,
                eval_metric='mlogloss',
                n_jobs=-1,
                verbosity=0
            )
            
            # Apply cost-sensitive learning via sample weights
            model.fit(X_scaled, y, sample_weight=sample_weights)
            self.ensemble_models.append(model)
        
        # Store training configuration
        self.is_trained = True
        self.weight_strategy = weight_strategy
        self.class_weights = class_weights
        
        # Calculate training metrics using ensemble on original training data
        train_predictions = self.predict(X)
        train_accuracy = balanced_accuracy_score(y, train_predictions)
        
        # Cross-validation on original data with cost-sensitive ensemble
        print("Running cost-sensitive ensemble CV on original data...")
        from sklearn.model_selection import StratifiedKFold
        
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.config.RANDOM_STATE)
        cv_scores = []
        
        for train_idx, val_idx in skf.split(X_scaled, y):
            # Create temporary ensemble for this fold
            fold_models = []
            X_train_cv, X_val_cv = X_scaled[train_idx], X_scaled[val_idx]
            y_train_cv, y_val_cv = y[train_idx], y[val_idx]
            
            # Calculate weights for this fold
            fold_class_counts = dict(zip(*np.unique(y_train_cv, return_counts=True)))
            fold_class_weights = self._calculate_class_weights(fold_class_counts, weight_strategy)
            fold_sample_weights = np.array([fold_class_weights[label] for label in y_train_cv])
            
            # Train models for this fold
            for i in range(3):  # Use fewer models for CV speed
                fold_model = xgb.XGBClassifier(
                    n_estimators=self.config.XGB_N_ESTIMATORS,
                    max_depth=self.config.XGB_MAX_DEPTH,
                    learning_rate=self.config.XGB_LEARNING_RATE,
                    subsample=self.config.XGB_SUBSAMPLE,
                    colsample_bytree=self.config.XGB_COLSAMPLE_BYTREE,
                    reg_alpha=self.config.XGB_REG_ALPHA,
                    reg_lambda=self.config.XGB_REG_LAMBDA,
                    random_state=self.config.RANDOM_STATE + i,
                    eval_metric='mlogloss',
                    n_jobs=-1,
                    verbosity=0
                )
                fold_model.fit(X_train_cv, y_train_cv, sample_weight=fold_sample_weights)
                fold_models.append(fold_model)
            
            # Predict with fold ensemble
            fold_predictions = np.array([model.predict_proba(X_val_cv) for model in fold_models])
            ensemble_proba = np.mean(fold_predictions, axis=0)
            ensemble_pred = np.argmax(ensemble_proba, axis=1)
            
            fold_score = balanced_accuracy_score(y_val_cv, ensemble_pred)
            cv_scores.append(fold_score)
        
        cv_mean = np.mean(cv_scores)
        cv_std = np.std(cv_scores)
        
        print(f"Cost-sensitive ensemble CV: {cv_mean:.3f} (+/- {cv_std:.3f})")
        
        # Prepare metrics
        metrics = {
            'training_accuracy': float(train_accuracy),
            'cv_mean': float(cv_mean),
            'cv_std': float(cv_std),
            'weight_strategy': weight_strategy,
            'class_weights': {str(k): float(v) for k, v in class_weights.items()}
        }
        
        return metrics
    
    def _calculate_class_weights(self, class_counts: dict, strategy: str = "inverse_frequency") -> dict:
        """
        Calculate class weights for cost-sensitive learning.
        
        Args:
            class_counts: Dictionary of {class_id: count}
            strategy: Weight calculation strategy
            
        Returns:
            Dictionary of {class_id: weight}
        """
        total_samples = sum(class_counts.values())
        n_classes = len(class_counts)
        
        if strategy == "inverse_frequency":
            # Weight = total_samples / (n_classes * class_count)
            weights = {}
            for class_id, count in class_counts.items():
                weights[class_id] = total_samples / (n_classes * count)
                
        elif strategy == "sqrt_inverse":
            # Softer weighting: sqrt of inverse frequency
            weights = {}
            for class_id, count in class_counts.items():
                raw_weight = total_samples / (n_classes * count)
                weights[class_id] = np.sqrt(raw_weight)
                
        else:
            raise ValueError(f"Unknown weight strategy: {strategy}")
        
        # Normalize so majority class has weight 1.0
        majority_class = max(class_counts.keys(), key=lambda x: class_counts[x])
        normalization_factor = weights[majority_class]
        
        normalized_weights = {}
        for class_id, weight in weights.items():
            normalized_weights[class_id] = weight / normalization_factor
            
        return normalized_weights
    
    def train(self, X: List[Dict], y: np.ndarray) -> Dict[str, float]:
        """
        Train the XGBoost classifier using the original ensemble undersampling approach.
        
        Args:
            X: List of feature dictionaries
            y: Target labels
            
        Returns:
            Training metrics
        """
        # Convert feature dictionaries to DataFrame then to array
        if len(X) > 0 and isinstance(X[0], dict):
            feature_df = pd.DataFrame(X)
            X_array = feature_df.values
            self.feature_names = feature_df.columns.tolist()
        else:
            raise ValueError("Expected list of feature dictionaries")
        
        # Scale features for better XGBoost performance
        X_scaled = self.scaler.fit_transform(X_array)
        
        # Get class distribution
        unique_classes, class_counts = np.unique(y, return_counts=True)
        print(f"Original class distribution: {dict(zip(unique_classes, class_counts))}")
        
        # Implement ensemble undersampling strategy
        # Train multiple models on balanced subsets of data
        self.ensemble_models = []
        self.n_ensembles = 10
        
        # Find target size for balanced subsets (largest minority class)
        minority_counts = class_counts[unique_classes != 3]  # Exclude Peloid (class 3)
        target_size = int(np.max(minority_counts)) if len(minority_counts) > 0 else 500
        
        print(f"Training ensemble of {self.n_ensembles} models, each on {target_size * 4} balanced samples")
        
        # Create balanced subsets for ensemble training
        for ensemble_idx in range(self.n_ensembles):
            # Get indices for each class
            class_indices = {}
            for class_id in unique_classes:
                class_indices[class_id] = np.where(y == class_id)[0]
            
            # Build balanced subset
            subset_indices = []
            
            # Add all samples from minority classes (0, 1, 2)
            for class_id in [0, 1, 2]:
                if class_id in class_indices:
                    subset_indices.extend(class_indices[class_id])
            
            # Randomly undersample majority class (Peloid = 3)
            if 3 in class_indices and len(class_indices[3]) > target_size:
                peloid_sample = np.random.choice(
                    class_indices[3], 
                    size=target_size, 
                    replace=False
                )
                subset_indices.extend(peloid_sample)
            elif 3 in class_indices:
                subset_indices.extend(class_indices[3])
            
            # Create subset data
            subset_indices = np.array(subset_indices)
            X_subset = X_scaled[subset_indices]
            y_subset = y[subset_indices]
            
            # Verify balanced distribution
            unique_sub, counts_sub = np.unique(y_subset, return_counts=True)
            if ensemble_idx == 0:
                print(f"Balanced subset distribution: {dict(zip(unique_sub, counts_sub))}")
            
            # Train individual model on balanced subset
            model = xgb.XGBClassifier(
                n_estimators=self.config.XGB_N_ESTIMATORS,
                max_depth=self.config.XGB_MAX_DEPTH,
                learning_rate=self.config.XGB_LEARNING_RATE,
                subsample=self.config.XGB_SUBSAMPLE,
                colsample_bytree=self.config.XGB_COLSAMPLE_BYTREE,
                reg_alpha=self.config.XGB_REG_ALPHA,
                reg_lambda=self.config.XGB_REG_LAMBDA,
                random_state=self.config.RANDOM_STATE + ensemble_idx,
                eval_metric='mlogloss',
                n_jobs=-1,
                verbosity=0
            )
            
            # No sample weights needed - data is naturally balanced
            model.fit(X_subset, y_subset)
            self.ensemble_models.append(model)
        
        # Store ensemble as primary classifier for compatibility
        self.is_trained = True
        
        # Calculate training metrics using ensemble on original training data
        train_predictions = self.predict(X)
        train_accuracy = balanced_accuracy_score(y, train_predictions)
        
        # Cross-validation on original data with ensemble approach
        print("Running ensemble CV on original data for realistic validation...")
        from sklearn.model_selection import StratifiedKFold
        
        cv_scores = []
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.config.RANDOM_STATE)
        
        for train_idx, val_idx in skf.split(X_scaled, y):
            # Split original data
            X_train_cv, X_val_cv = X_scaled[train_idx], X_scaled[val_idx]
            y_train_cv, y_val_cv = y[train_idx], y[val_idx]
            
            # Create ensemble for this CV fold
            fold_ensemble = []
            
            # Get class distribution for this fold
            unique_cv, counts_cv = np.unique(y_train_cv, return_counts=True)
            minority_cv = counts_cv[unique_cv != 3]
            target_cv = int(np.max(minority_cv)) if len(minority_cv) > 0 else 100
            
            # Train smaller ensemble for CV (5 models)
            for ens_idx in range(5):
                # Get class indices for this fold
                class_idx_cv = {}
                for class_id in unique_cv:
                    class_idx_cv[class_id] = np.where(y_train_cv == class_id)[0]
                
                # Build balanced subset for this fold
                subset_cv = []
                
                # Add minority classes
                for class_id in [0, 1, 2]:
                    if class_id in class_idx_cv:
                        subset_cv.extend(class_idx_cv[class_id])
                
                # Undersample majority class
                if 3 in class_idx_cv and len(class_idx_cv[3]) > target_cv:
                    peloid_cv = np.random.choice(
                        class_idx_cv[3], 
                        size=target_cv, 
                        replace=False
                    )
                    subset_cv.extend(peloid_cv)
                elif 3 in class_idx_cv:
                    subset_cv.extend(class_idx_cv[3])
                
                # Train fold model
                subset_cv = np.array(subset_cv)
                X_subset_cv = X_train_cv[subset_cv]
                y_subset_cv = y_train_cv[subset_cv]
                
                fold_model = clone(self.classifier)
                fold_model.set_params(random_state=self.config.RANDOM_STATE + ens_idx)
                fold_model.fit(X_subset_cv, y_subset_cv)
                fold_ensemble.append(fold_model)
            
            # Ensemble prediction on validation fold
            fold_predictions = np.array([model.predict_proba(X_val_cv) for model in fold_ensemble])
            avg_probas = np.mean(fold_predictions, axis=0)
            ensemble_preds = np.argmax(avg_probas, axis=1)
            
            # Calculate CV score
            cv_score = balanced_accuracy_score(y_val_cv, ensemble_preds)
            cv_scores.append(cv_score)
        
        cv_scores = np.array(cv_scores)
        print(f"Ensemble CV on original data: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")
        
        metrics = {
            'train_balanced_accuracy': train_accuracy,
            'cv_balanced_mean': cv_scores.mean(),
            'cv_balanced_std': cv_scores.std(),
            'n_samples_original': len(X),
            'n_ensemble_models': self.n_ensembles,
            'n_features': X_array.shape[1] if len(X) > 0 else 0,
            'original_class_distribution': dict(zip(unique_classes.tolist(), class_counts.tolist())),
            'balanced_subset_size': target_size * 4
        }
        
        return metrics
    
    def predict(self, X: List[Dict]) -> np.ndarray:
        """Make predictions using ensemble averaging and optimal thresholds if available."""
        if not self.is_trained:
            raise ValueError("Classifier must be trained before making predictions")
        
        # Use optimal thresholds if available, otherwise fall back to argmax
        if hasattr(self, 'optimal_thresholds') and self.optimal_thresholds is not None:
            return self.predict_with_thresholds(X, self.optimal_thresholds)
        
        # Convert feature dictionaries to array
        if len(X) > 0 and isinstance(X[0], dict):
            feature_df = pd.DataFrame(X)
            # Check for missing features
            missing_features = set(self.feature_names) - set(feature_df.columns)
            if missing_features:
                print(f"Warning: Missing features filled with 0: {missing_features}")
            feature_df = feature_df.reindex(columns=self.feature_names, fill_value=0)
            X_array = feature_df.values
        else:
            raise ValueError("Expected list of feature dictionaries")
        
        # Scale features
        X_scaled = self.scaler.transform(X_array)
        
        # Get predictions from all ensemble models
        ensemble_predictions = np.array([model.predict_proba(X_scaled) for model in self.ensemble_models])
        
        # Average probabilities (soft voting)
        avg_probabilities = np.mean(ensemble_predictions, axis=0)
        
        # Final predictions
        final_predictions = np.argmax(avg_probabilities, axis=1)
        
        return final_predictions
    
    def predict_proba(self, X: List[Dict]) -> np.ndarray:
        """Make probability predictions using ensemble averaging."""
        if not self.is_trained:
            raise ValueError("Classifier must be trained before making predictions")
        
        # Convert feature dictionaries to array
        if len(X) > 0 and isinstance(X[0], dict):
            feature_df = pd.DataFrame(X)
            # Check for missing features
            missing_features = set(self.feature_names) - set(feature_df.columns)
            if missing_features:
                print(f"Warning: Missing features filled with 0: {missing_features}")
            feature_df = feature_df.reindex(columns=self.feature_names, fill_value=0)
            X_array = feature_df.values
        else:
            raise ValueError("Expected list of feature dictionaries")
        
        # Scale features
        X_scaled = self.scaler.transform(X_array)
        
        # Get probability predictions from all ensemble models
        ensemble_probas = np.array([model.predict_proba(X_scaled) for model in self.ensemble_models])
        
        # Average probabilities across ensemble
        avg_probabilities = np.mean(ensemble_probas, axis=0)
        
        return avg_probabilities
    
    def evaluate(self, X: List[Dict], y: np.ndarray) -> Dict[str, any]:
        """Evaluate XGBoost classifier performance on test data."""
        predictions = self.predict(X)
        probabilities = self.predict_proba(X)
        # Use balanced accuracy as primary metric
        balanced_acc = balanced_accuracy_score(y, predictions)
        conf_matrix = confusion_matrix(y, predictions)

        # Classification report with zero-division protection
        class_report = classification_report(y, predictions, output_dict=True, zero_division=0)

        # Macro and weighted precision/recall/f1
        precision_weighted = precision_score(y, predictions, average='weighted', zero_division=0)
        recall_weighted = recall_score(y, predictions, average='weighted', zero_division=0)
        f1_weighted = f1_score(y, predictions, average='weighted', zero_division=0)

        precision_macro = precision_score(y, predictions, average='macro', zero_division=0)
        recall_macro = recall_score(y, predictions, average='macro', zero_division=0)
        f1_macro = f1_score(y, predictions, average='macro', zero_division=0)

        # Per-class metrics
        per_precision, per_recall, per_f1, per_support = precision_recall_fscore_support(
            y, predictions, average=None, zero_division=0
        )

        unique_labels = list(np.unique(y))
        per_class_metrics = {}
        for i, lbl in enumerate(unique_labels):
            per_class_metrics[int(lbl)] = {
                'precision': float(per_precision[i]),
                'recall': float(per_recall[i]),
                'f1': float(per_f1[i]),
                'support': int(per_support[i])
            }

        # Confidence statistics
        max_probs = np.max(probabilities, axis=1)
        confidence_mean = float(np.mean(max_probs))
        confidence_std = float(np.std(max_probs))

        return {
            'balanced_accuracy': float(balanced_acc),
            'confusion_matrix': conf_matrix,
            'classification_report': class_report,
            'precision_weighted': float(precision_weighted),
            'recall_weighted': float(recall_weighted),
            'f1_weighted': float(f1_weighted),
            'precision_macro': float(precision_macro),
            'recall_macro': float(recall_macro),
            'f1_macro': float(f1_macro),
            'per_class_metrics': per_class_metrics,
            'confidence_mean': confidence_mean,
            'confidence_std': confidence_std,
            'n_test_samples': int(len(y))
        }
    
    def save(self, filepath: Path) -> None:
        """Save trained ensemble classifier to file."""
        if not self.is_trained:
            raise ValueError("Cannot save untrained classifier")
        
        model_data = {
            'ensemble_models': self.ensemble_models,
            'n_ensembles': self.n_ensembles,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'optimal_thresholds': getattr(self, 'optimal_thresholds', None),
            'config': {
                'n_estimators': self.config.XGB_N_ESTIMATORS,
                'max_depth': self.config.XGB_MAX_DEPTH,
                'learning_rate': self.config.XGB_LEARNING_RATE,
                'random_state': self.config.RANDOM_STATE
            }
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load(self, filepath: Path) -> None:
        """Load trained ensemble classifier from file."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.ensemble_models = model_data['ensemble_models']
        self.n_ensembles = model_data['n_ensembles']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        self.optimal_thresholds = model_data.get('optimal_thresholds', None)
        self.is_trained = True
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get aggregated feature importance from ensemble models."""
        if not self.is_trained or self.feature_names is None:
            return {}
        
        # Aggregate feature importances across ensemble
        all_importances = np.array([model.feature_importances_ for model in self.ensemble_models])
        avg_importances = np.mean(all_importances, axis=0)
        
        return dict(zip(self.feature_names, avg_importances))
    

    
    def optimize_thresholds(self, X_val: List[Dict], y_val: np.ndarray, 
                          metric: str = 'f1', class_weights: Dict[int, float] = None) -> Dict[int, float]:
        """
        Optimize per-class prediction thresholds to improve precision-recall balance.
        
        Args:
            X_val: Validation feature data
            y_val: True validation labels
            metric: Optimization metric ('f1', 'precision', 'balanced_accuracy')
            class_weights: Optional weights for each class in optimization
            
        Returns:
            Dictionary mapping class IDs to optimal thresholds
        """
        print(f"🎯 OPTIMIZING PREDICTION THRESHOLDS (metric: {metric})")
        print("=" * 60)
        
        if not self.is_trained:
            raise ValueError("Model must be trained before threshold optimization!")
        
        # Get class probabilities
        probas = self.predict_proba(X_val)
        n_classes = probas.shape[1]
        
        # Ensure y_val is numpy array
        y_val = np.array(y_val)
        
        print(f"Validation samples: {len(y_val)}")
        print(f"Classes: {n_classes}")
        
        # Default equal weights if not provided
        if class_weights is None:
            class_weights = {i: 1.0 for i in range(n_classes)}
        
        # Optimize threshold for each class
        optimal_thresholds = {}
        
        for class_id in range(n_classes):
            print(f"\\nOptimizing threshold for class {class_id}...")
            
            # Binary classification: this class vs all others
            y_binary = (y_val == class_id).astype(int)
            class_probas = probas[:, class_id]
            
            # Skip if no positive samples for this class
            if np.sum(y_binary) == 0:
                print(f"  No positive samples for class {class_id}, using default threshold 0.5")
                optimal_thresholds[class_id] = 0.5
                continue
            
            # Try different thresholds
            thresholds = np.linspace(0.1, 0.9, 81)  # 0.1 to 0.9 in steps of 0.01
            best_score = -np.inf
            best_threshold = 0.5
            
            for threshold in thresholds:
                y_pred_binary = (class_probas >= threshold).astype(int)
                
                # Calculate metrics
                tp = np.sum((y_binary == 1) & (y_pred_binary == 1))
                fp = np.sum((y_binary == 0) & (y_pred_binary == 1))
                fn = np.sum((y_binary == 1) & (y_pred_binary == 0))
                
                # Avoid division by zero
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                
                if metric == 'f1':
                    score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
                elif metric == 'precision':
                    score = precision
                elif metric == 'balanced_accuracy':
                    tn = np.sum((y_binary == 0) & (y_pred_binary == 0))
                    sensitivity = recall  # Same as recall
                    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
                    score = (sensitivity + specificity) / 2
                else:
                    raise ValueError(f"Unknown metric: {metric}")
                
                # Weight the score by class importance
                weighted_score = score * class_weights.get(class_id, 1.0)
                
                if weighted_score > best_score:
                    best_score = weighted_score
                    best_threshold = threshold
            
            optimal_thresholds[class_id] = best_threshold
            print(f"  Best threshold: {best_threshold:.3f} (score: {best_score:.3f})")
        
        self.optimal_thresholds = optimal_thresholds
        print(f"\n✅ Threshold optimization complete!")
        print(f"Optimal thresholds: {optimal_thresholds}")
        
        return optimal_thresholds
    
    def save_optimized_thresholds(self, filepath: Path) -> None:
        """Save the current model with optimized thresholds."""
        if not hasattr(self, 'optimal_thresholds') or self.optimal_thresholds is None:
            raise ValueError("No optimal thresholds found. Run optimize_thresholds() first.")
        
        print(f"💾 Saving model with optimized thresholds to {filepath}...")
        self.save(filepath)
        print(f"✅ Model saved with thresholds: {self.optimal_thresholds}")
    
    def predict_with_thresholds(self, X: List[Dict], thresholds: Dict[int, float] = None) -> np.ndarray:
        """
        Make predictions using optimized thresholds.
        
        Args:
            X: Feature data
            thresholds: Per-class thresholds (uses self.optimal_thresholds if None)
            
        Returns:
            Predicted class labels
        """
        # Use stored thresholds if none provided
        if thresholds is None:
            thresholds = getattr(self, 'optimal_thresholds', None)
            if thresholds is None:
                print("Warning: No thresholds provided, using default argmax")
                return self.predict(X)
        
        # Get class probabilities
        probas = self.predict_proba(X)
        n_samples, n_classes = probas.shape
        
        predictions = []
        
        for i in range(n_samples):
            sample_probas = probas[i]
            
            # Check which classes exceed their thresholds
            candidates = []
            for class_id in range(n_classes):
                threshold = thresholds.get(class_id, 0.5)
                if sample_probas[class_id] >= threshold:
                    candidates.append((class_id, sample_probas[class_id]))
            
            if candidates:
                # If multiple candidates, choose the one with highest probability
                best_class = max(candidates, key=lambda x: x[1])[0]
                predictions.append(best_class)
            else:
                # If no class meets threshold, fall back to highest probability
                predictions.append(np.argmax(sample_probas))
        
        return np.array(predictions)
    
    def evaluate_with_thresholds(self, X_test: List[Dict], y_test: np.ndarray, 
                                thresholds: Dict[int, float] = None) -> Dict[str, float]:
        """
        Evaluate model performance using optimized thresholds.
        
        Args:
            X_test: Test feature data
            y_test: True test labels  
            thresholds: Per-class thresholds
            
        Returns:
            Dictionary of evaluation metrics
        """
        print("🎯 EVALUATING WITH OPTIMIZED THRESHOLDS")
        print("=" * 50)
        
        # Get predictions with thresholds
        y_pred = self.predict_with_thresholds(X_test, thresholds)
        
        # Calculate metrics
        balanced_acc = balanced_accuracy_score(y_test, y_pred)
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            y_test, y_pred, average=None, zero_division=0
        )
        
        # Macro averages
        macro_precision = np.mean(precision)
        macro_recall = np.mean(recall)
        macro_f1 = np.mean(f1)
        
        # Weighted averages
        weighted_precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        weighted_recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        weighted_f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        results = {
            'balanced_accuracy': balanced_acc,
            'macro_precision': macro_precision,
            'macro_recall': macro_recall,
            'macro_f1': macro_f1,
            'weighted_precision': weighted_precision,
            'weighted_recall': weighted_recall,
            'weighted_f1': weighted_f1,
            'per_class_precision': precision.tolist(),
            'per_class_recall': recall.tolist(), 
            'per_class_f1': f1.tolist(),
            'per_class_support': support.tolist()
        }
        
        print(f"Balanced Accuracy: {balanced_acc:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")
        print(f"Weighted F1: {weighted_f1:.4f}")
        
        return results