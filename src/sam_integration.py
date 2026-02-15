"""
SAM (Segment Anything Model) integration for geological image segmentation.
Handles SAM model loading, inference, and integration with the classifier.
"""
import torch
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import json

from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

from .config import Config
from .classifier import GeologyClassifier


class SAMProcessor:
    """Handles SAM model operations for geological image segmentation."""
    
    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.sam = None
        self.mask_generator = None
        
    def load_sam_model(self) -> None:
        """Load SAM model from checkpoint."""
        print(f"Loading SAM model on {self.device}...")
        
        self.sam = sam_model_registry[self.config.SAM_MODEL_TYPE](
            checkpoint=str(self.config.SAM_CHECKPOINT_PATH)
        )
        self.sam.to(device=self.device)
        
        self.mask_generator = SamAutomaticMaskGenerator(
            model=self.sam,
            points_per_side=self.config.SAM_POINTS_PER_SIDE,
            pred_iou_thresh=self.config.SAM_PRED_IOU_THRESH,
            stability_score_thresh=self.config.SAM_STABILITY_SCORE_THRESH,
            crop_n_layers=self.config.SAM_CROP_N_LAYERS,
            crop_n_points_downscale_factor=self.config.SAM_CROP_N_POINTS_DOWNSCALE_FACTOR,
            min_mask_region_area=self.config.SAM_MIN_MASK_REGION_AREA
        )
        
        print("SAM model loaded successfully")
    
    def generate_masks(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Generate masks for an image using SAM.
        
        Args:
            image: RGB image array
            
        Returns:
            List of mask dictionaries with segmentation info
        """
        if self.mask_generator is None:
            raise ValueError("SAM model not loaded. Call load_sam_model() first.")
        
        masks = self.mask_generator.generate(image)
        return masks
    
    def process_image(self, image_path: Path) -> List[Dict[str, Any]]:
        """
        Process a single image through SAM segmentation.
        
        Args:
            image_path: Path to image file
            
        Returns:
            List of processed masks with metadata
        """
        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Generate masks
        masks = self.generate_masks(image_rgb)
        
        # Add metadata to masks
        for i, mask in enumerate(masks):
            mask['image_path'] = str(image_path)
            mask['mask_id'] = i
            mask['image_shape'] = image_rgb.shape
        
        return masks


class FaciesNetPipeline:
    """Complete pipeline integrating SAM segmentation with geological classifier."""
    
    def __init__(self, config: Config):
        self.config = config
        self.sam_processor = SAMProcessor(config)
        self.classifier = GeologyClassifier(config)
        self.class_names = config.CLASS_NAMES
        
    def setup(self, classifier_path: Optional[Path] = None) -> None:
        """Setup the complete pipeline."""
        # Load SAM model
        self.sam_processor.load_sam_model()
        
        # Load or train classifier
        if classifier_path and classifier_path.exists():
            print(f"Loading classifier from {classifier_path}")
            self.classifier.load(classifier_path)
        else:
            print("No classifier provided - must train before inference")
    
    def train_classifier(self, fold_files: List[Path]) -> Dict[str, float]:
        """Train the geological classifier on fold data."""
        print("Preparing training data...")
        X, y = self.classifier.prepare_training_data(fold_files)
        
        print(f"Training classifier on {len(X)} samples...")
        metrics = self.classifier.train(X, y)
        
        return metrics
    
    def process_single_image(self, image_path: Path, 
                           min_confidence: float = 0.5,
                           min_area: int = 1000) -> Dict[str, Any]:
        """
        Process a single image through the complete pipeline.
        
        Args:
            image_path: Path to image file
            min_confidence: Minimum classification confidence threshold
            min_area: Minimum mask area threshold
            
        Returns:
            Processing results with detected facies
        """
        # Generate SAM masks
        masks = self.sam_processor.process_image(image_path)
        
        # Load image for feature extraction
        image = cv2.imread(str(image_path))
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        results = {
            'image_path': str(image_path),
            'total_masks': len(masks),
            'processed_masks': 0,
            'detected_facies': [],
            'processing_stats': {}
        }
        
        features_list = []
        valid_masks = []
        
        # Extract features from each mask
        for mask_data in masks:
            mask = mask_data['segmentation']
            area = mask_data['area']
            
            # Filter by area
            if area < min_area:
                continue
            
            try:
                # Extract features
                feature_dict = self.classifier.feature_extractor.extract_mask_features(
                    image_rgb, mask.astype(np.uint8)
                )
                features_list.append(feature_dict)
                valid_masks.append(mask_data)
                
            except Exception as e:
                print(f"Error extracting features from mask: {e}")
                continue
        
        results['processed_masks'] = len(features_list)
        
        # Classify masks if any valid features extracted
        if features_list:
            try:
                # Get predictions and probabilities
                predictions = self.classifier.predict(features_list)
                probabilities = self.classifier.predict_proba(features_list)
                
                # Process results
                for i, (pred, probs, mask_data) in enumerate(zip(predictions, probabilities, valid_masks)):
                    confidence = np.max(probs)
                    
                    # Filter by confidence
                    if confidence >= min_confidence:
                        facies_result = {
                            'mask_id': i,
                            'predicted_class': int(pred),
                            'class_name': self.class_names[pred],
                            'confidence': float(confidence),
                            'area': int(mask_data['area']),
                            'bbox': mask_data['bbox'],
                            'stability_score': float(mask_data['stability_score']),
                            'predicted_iou': float(mask_data['predicted_iou'])
                        }
                        results['detected_facies'].append(facies_result)
                
                # Calculate processing statistics
                confidences = [f['confidence'] for f in results['detected_facies']]
                if confidences:
                    results['processing_stats'] = {
                        'mean_confidence': float(np.mean(confidences)),
                        'std_confidence': float(np.std(confidences)),
                        'detection_rate': len(results['detected_facies']) / results['total_masks'],
                        'class_distribution': self._get_class_distribution(results['detected_facies'])
                    }
                
            except Exception as e:
                print(f"Error during classification: {e}")
                results['error'] = str(e)
        
        return results
    
    def process_batch(self, image_paths: List[Path], 
                     min_confidence: float = 0.5,
                     min_area: int = 1000,
                     save_results: bool = True) -> Dict[str, Any]:
        """
        Process multiple images through the pipeline.
        
        Args:
            image_paths: List of paths to image files
            min_confidence: Minimum classification confidence threshold
            min_area: Minimum mask area threshold
            save_results: Whether to save results to file
            
        Returns:
            Batch processing results
        """
        batch_results = {
            'total_images': len(image_paths),
            'processed_images': 0,
            'failed_images': 0,
            'results': [],
            'summary_stats': {}
        }
        
        for i, image_path in enumerate(image_paths):
            print(f"Processing {i+1}/{len(image_paths)}: {image_path.name}")
            
            try:
                result = self.process_single_image(image_path, min_confidence, min_area)
                batch_results['results'].append(result)
                batch_results['processed_images'] += 1
                
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                batch_results['failed_images'] += 1
                batch_results['results'].append({
                    'image_path': str(image_path),
                    'error': str(e)
                })
        
        # Calculate summary statistics
        batch_results['summary_stats'] = self._calculate_batch_stats(batch_results['results'])
        
        # Save results if requested
        if save_results:
            output_file = self.config.SAM_RESULTS_DIR / 'batch_processing_results.json'
            self._save_results(batch_results, output_file)
        
        return batch_results
    
    def evaluate_on_test_set(self, test_coco_file: Path) -> Dict[str, Any]:
        """
        Evaluate pipeline performance on test set with ground truth.
        
        Args:
            test_coco_file: Path to test set COCO file
            
        Returns:
            Evaluation results
        """
        print("Loading test set...")
        with open(test_coco_file, 'r') as f:
            test_data = json.load(f)
        
        # Extract ground truth features and labels
        print("Extracting ground truth features...")
        X_test, y_test = self.classifier._extract_features_from_coco(test_data)
        
        # Evaluate classifier
        print("Evaluating classifier...")
        eval_results = self.classifier.evaluate(X_test, y_test)
        
        # Process test images through SAM pipeline
        print("Processing test images through SAM pipeline...")
        image_lookup = {img['id']: img for img in test_data['images']}
        unique_images = list(set(img['file_name'] for img in test_data['images']))
        image_paths = [self.config.RAW_DATA_DIR / img_name for img_name in unique_images]
        
        sam_results = self.process_batch(image_paths, save_results=False)
        
        # Combine results
        evaluation = {
            'classifier_performance': eval_results,
            'sam_processing_results': sam_results,
            'test_set_info': {
                'n_images': len(unique_images),
                'n_annotations': len(test_data['annotations']),
                'n_categories': len(test_data['categories'])
            }
        }
        
        # Save evaluation results
        output_file = self.config.SAM_RESULTS_DIR / 'test_set_evaluation.json'
        self._save_results(evaluation, output_file)
        
        return evaluation
    
    def _get_class_distribution(self, detections: List[Dict[str, Any]]) -> Dict[str, int]:
        """Calculate class distribution from detections."""
        distribution = {name: 0 for name in self.class_names}
        for detection in detections:
            class_name = detection['class_name']
            distribution[class_name] += 1
        return distribution
    
    def _calculate_batch_stats(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate summary statistics for batch results."""
        valid_results = [r for r in results if 'error' not in r]
        
        if not valid_results:
            return {'error': 'No valid results to analyze'}
        
        total_detections = sum(len(r['detected_facies']) for r in valid_results)
        total_masks = sum(r['total_masks'] for r in valid_results)
        
        all_confidences = []
        class_counts = {name: 0 for name in self.class_names}
        
        for result in valid_results:
            for detection in result['detected_facies']:
                all_confidences.append(detection['confidence'])
                class_counts[detection['class_name']] += 1
        
        stats = {
            'total_detections': total_detections,
            'total_masks_generated': total_masks,
            'detection_efficiency': total_detections / total_masks if total_masks > 0 else 0,
            'mean_confidence': float(np.mean(all_confidences)) if all_confidences else 0,
            'std_confidence': float(np.std(all_confidences)) if all_confidences else 0,
            'class_distribution': class_counts,
            'images_with_detections': sum(1 for r in valid_results if len(r['detected_facies']) > 0)
        }
        
        return stats
    
    def _save_results(self, results: Dict[str, Any], filepath: Path) -> None:
        """Save results to JSON file."""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert numpy types for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            return obj
        
        def clean_for_json(data):
            if isinstance(data, dict):
                return {k: clean_for_json(v) for k, v in data.items()}
            elif isinstance(data, list):
                return [clean_for_json(item) for item in data]
            else:
                return convert_numpy(data)
        
        cleaned_results = clean_for_json(results)
        
        with open(filepath, 'w') as f:
            json.dump(cleaned_results, f, indent=2)
        
        print(f"Results saved to {filepath}")