"""
Classifier module for geological facies classification.
Handles training and inference for the Random Forest classifier.
"""
import json
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_fscore_support,
    balanced_accuracy_score,
)
from sklearn.preprocessing import StandardScaler
from typing import Dict, List, Tuple, Optional

from .config import Config
from .features import FeatureExtractor


class GeologyClassifier:
    """Random Forest classifier for geological facies classification."""
    
    def __init__(self, config: Config):
        self.config = config
        self.feature_extractor = FeatureExtractor(
            lbp_radius=config.LBP_RADIUS,
            lbp_points=config.LBP_POINTS,
            color_bins=config.COLOR_HISTOGRAM_BINS,
            texture_bins=config.TEXTURE_HISTOGRAM_BINS
        )
        self.classifier = RandomForestClassifier(
            n_estimators=config.N_ESTIMATORS,
            random_state=config.RANDOM_STATE,
            class_weight='balanced',
            n_jobs=-1
        )
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_names = None
        
    def prepare_training_data(self, coco_files: List[Path]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare training data from COCO annotation files.
        
        Args:
            coco_files: List of paths to COCO training files
            
        Returns:
            X: Feature matrix
            y: Target labels
        """
        all_features = []
        all_labels = []
        
        for coco_file in coco_files:
            with open(coco_file, 'r') as f:
                coco_data = json.load(f)
            
            features, labels = self._extract_features_from_coco(coco_data)
            all_features.extend(features)
            all_labels.extend(labels)
        
        # Keep features as a list of dicts so downstream code can convert to DataFrame
        X = all_features
        y = np.array(all_labels)

        # Store feature names for later use
        if len(all_features) > 0:
            self.feature_names = list(all_features[0].keys())

        return X, y
    
    def _extract_features_from_coco(self, coco_data: Dict) -> Tuple[List[Dict], List[int]]:
        """Extract features from COCO format data."""
        import cv2
        from PIL import Image
        
        features = []
        labels = []
        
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
                
                # Extract features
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
    
    def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        Train the classifier on the provided data.
        
        Args:
            X: Feature matrix
            y: Target labels
            
        Returns:
            Training metrics
        """
        # Convert feature dictionaries to array if necessary
        if len(X) > 0 and isinstance(X[0], dict):
            feature_df = pd.DataFrame(X)
            X = feature_df.values
            self.feature_names = feature_df.columns.tolist()
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train classifier
        self.classifier.fit(X_scaled, y)
        self.is_trained = True
        
        # Calculate training metrics using balanced accuracy for imbalanced data
        from sklearn.metrics import balanced_accuracy_score
        train_predictions = self.classifier.predict(X_scaled)
        train_accuracy = balanced_accuracy_score(y, train_predictions)
        
        # Cross-validation using balanced_accuracy for imbalanced data
        cv_scores = cross_val_score(
            self.classifier, X_scaled, y, 
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=self.config.RANDOM_STATE),
            scoring='balanced_accuracy'
        )
        
        metrics = {
            'train_balanced_accuracy': train_accuracy,
            'cv_balanced_mean': cv_scores.mean(),
            'cv_balanced_std': cv_scores.std(),
            'n_samples': len(X),
            'n_features': X.shape[1] if len(X) > 0 else 0
        }
        
        return metrics
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions on new data."""
        if not self.is_trained:
            raise ValueError("Classifier must be trained before making predictions")
        
        # Convert feature dictionaries to array if necessary
        if len(X) > 0 and isinstance(X[0], dict):
            feature_df = pd.DataFrame(X)
            X = feature_df.reindex(columns=self.feature_names, fill_value=0).values
        
        X_scaled = self.scaler.transform(X)
        return self.classifier.predict(X_scaled)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Make probability predictions on new data."""
        if not self.is_trained:
            raise ValueError("Classifier must be trained before making predictions")
        
        # Convert feature dictionaries to array if necessary
        if len(X) > 0 and isinstance(X[0], dict):
            feature_df = pd.DataFrame(X)
            X = feature_df.reindex(columns=self.feature_names, fill_value=0).values
        
        X_scaled = self.scaler.transform(X)
        return self.classifier.predict_proba(X_scaled)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, any]:
        """Evaluate classifier performance on test data."""
        predictions = self.predict(X)
        probabilities = self.predict_proba(X)
        # Basic accuracy and balanced accuracy for imbalanced datasets
        accuracy = accuracy_score(y, predictions)
        balanced_acc = balanced_accuracy_score(y, predictions)

        # Confusion matrix (raw counts)
        conf_matrix = confusion_matrix(y, predictions)

        # Classification report with safe zero-division handling
        class_report = classification_report(y, predictions, output_dict=True, zero_division=0)

        # Macro and weighted precision/recall/f1
        precision_weighted = precision_score(y, predictions, average='weighted', zero_division=0)
        recall_weighted = recall_score(y, predictions, average='weighted', zero_division=0)
        f1_weighted = f1_score(y, predictions, average='weighted', zero_division=0)

        precision_macro = precision_score(y, predictions, average='macro', zero_division=0)
        recall_macro = recall_score(y, predictions, average='macro', zero_division=0)
        f1_macro = f1_score(y, predictions, average='macro', zero_division=0)

        # Per-class metrics (precision, recall, f1, support)
        per_precision, per_recall, per_f1, per_support = precision_recall_fscore_support(
            y, predictions, average=None, zero_division=0
        )

        # Map per-class metrics to class names if available
        if self.feature_names is None:
            class_labels = list(np.unique(y))
        else:
            # Prefer numeric labels from y for indexing; class names may be provided in config
            class_labels = list(np.unique(y))

        per_class_metrics = {}
        for i, lbl in enumerate(class_labels):
            per_class_metrics[int(lbl)] = {
                'precision': float(per_precision[i]),
                'recall': float(per_recall[i]),
                'f1': float(per_f1[i]),
                'support': int(per_support[i])
            }

        # Confidence statistics from prediction probabilities
        max_probs = np.max(probabilities, axis=1)
        confidence_mean = float(np.mean(max_probs))
        confidence_std = float(np.std(max_probs))

        return {
            'accuracy': float(accuracy),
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
        """Save trained classifier to file."""
        if not self.is_trained:
            raise ValueError("Cannot save untrained classifier")
        
        model_data = {
            'classifier': self.classifier,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'config': {
                'n_estimators': self.config.N_ESTIMATORS,
                'random_state': self.config.RANDOM_STATE
            }
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load(self, filepath: Path) -> None:
        """Load trained classifier from file."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.classifier = model_data['classifier']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        self.is_trained = True
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance from trained classifier."""
        if not self.is_trained or self.feature_names is None:
            return {}
        
        importances = self.classifier.feature_importances_
        return dict(zip(self.feature_names, importances))