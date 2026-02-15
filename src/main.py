"""
Main execution module for FaciesNet geological classification system.
Provides command-line interface and high-level workflow functions.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import List

# Handle imports for both module execution and direct script execution
if __name__ == '__main__' and __package__ is None:
    # Running as script - add parent directory to path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.config import Config
    from src.xgb_classifier import XGBoostGeologyClassifier
    from src.focal_loss_classifier import FocalLossClassifier
    from src.binary_cascade_classifier import BinaryCascadeClassifier
    # Import SAM integration only when needed
    FaciesNetPipeline = None
else:
    # Running as module
    from .config import Config
    from .xgb_classifier import XGBoostGeologyClassifier
    from .focal_loss_classifier import FocalLossClassifier
    from .binary_cascade_classifier import BinaryCascadeClassifier
    # Import SAM integration only when needed
    FaciesNetPipeline = None



def train_classifier(config: Config, output_dir: Path = None) -> None:
    """Train the geological classifier directly on fold data."""
    if output_dir is None:
        output_dir = config.SAM_CLASSIFIER_DIR
    
    # Import classifier directly (no SAM dependency)
    if __name__ == '__main__' and __package__ is None:
        from src.classifier import GeologyClassifier
    else:
        from .classifier import GeologyClassifier
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize classifier
    classifier = GeologyClassifier(config)
    
    # Get training fold files (all training folds)
    fold_files = []
    for fold_num in range(1, 6):
        train_file = config.PROCESSED_COCO_DIR / f'fold{fold_num}_train.json'
        if train_file.exists():
            fold_files.append(train_file)
    
    print(f"Training classifier on {len(fold_files)} folds...")
    
    # Prepare training data
    print("Extracting features from training data...")
    X, y = classifier.prepare_training_data(fold_files)
    # Determine number of features per sample (handle dicts / object arrays)
    if len(X) == 0:
        n_features = 0
    else:
        first = X[0]
        if isinstance(first, dict):
            n_features = len(first)
        else:
            try:
                n_features = X.shape[1]
            except Exception:
                # fallback for unexpected 1D / object arrays
                n_features = 1

    print(f"Extracted {len(X)} samples with {n_features} features each")
    
    # Train classifier
    print("Training Random Forest classifier...")
    metrics = classifier.train(X, y)
    
    # Save trained classifier
    classifier_path = output_dir / 'trained_classifier.pkl'
    classifier.save(classifier_path)
    
    # Save training metrics
    metrics_path = output_dir / 'training_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2, default=str)
    
    # Print results
    print("="*50)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("="*50)
    print(f"Training samples: {metrics['n_samples']}")
    print(f"Features: {metrics['n_features']}")
    print(f"Training balanced accuracy: {metrics['train_balanced_accuracy']:.3f}")
    print(f"CV balanced accuracy: {metrics['cv_balanced_mean']:.3f} (+/- {metrics['cv_balanced_std']:.3f})")
    print(f"Classifier saved to: {classifier_path}")
    print(f"Metrics saved to: {metrics_path}")
    print(f"Training metrics: {metrics}")


def process_all_images(config: Config, classifier_path: Path = None) -> None:
    """Process all raw images through the complete pipeline."""
    # Import SAM integration when needed
    if __name__ == '__main__' and __package__ is None:
        from src.sam_integration import FaciesNetPipeline
    else:
        from .sam_integration import FaciesNetPipeline
        
    pipeline = FaciesNetPipeline(config)
    
    # Setup pipeline
    if classifier_path is None:
        classifier_path = config.SAM_CLASSIFIER_DIR / 'trained_classifier.pkl'
    
    pipeline.setup(classifier_path)
    
    # Get all raw images
    image_paths = list(config.RAW_DATA_DIR.glob('*.json'))  # Assuming image files
    image_paths = [p for p in config.RAW_DATA_DIR.iterdir() if p.suffix.lower() in ['.jpg', '.jpeg', '.png', '.tiff', '.tif']]
    
    if not image_paths:
        print("No image files found in raw data directory")
        return
    
    print(f"Processing {len(image_paths)} images...")
    
    # Process batch
    results = pipeline.process_batch(
        image_paths,
        min_confidence=config.MIN_CONFIDENCE_THRESHOLD,
        min_area=config.MIN_MASK_AREA,
        save_results=True
    )
    
    print(f"Batch processing completed. Results saved to {config.SAM_RESULTS_DIR}")
    print(f"Summary: {results['summary_stats']}")


def evaluate_test_set(config: Config, classifier_path: Path = None) -> None:
    """Evaluate pipeline performance on test set."""
    # Import SAM integration when needed
    if __name__ == '__main__' and __package__ is None:
        from src.sam_integration import FaciesNetPipeline
    else:
        from .sam_integration import FaciesNetPipeline
        
    pipeline = FaciesNetPipeline(config)
    
    # Setup pipeline
    if classifier_path is None:
        classifier_path = config.SAM_CLASSIFIER_DIR / 'trained_classifier.pkl'
    
    pipeline.setup(classifier_path)
    
    # Evaluate on test set
    test_file = config.PROCESSED_COCO_DIR / 'test_set.json'
    if not test_file.exists():
        print(f"Test set file not found: {test_file}")
        return
    
    print("Evaluating on test set...")
    results = pipeline.evaluate_on_test_set(test_file)
    
    # Print key results
    classifier_acc = results['classifier_performance']['accuracy']
    sam_stats = results['sam_processing_results']['summary_stats']
    
    print(f"Test Set Evaluation Results:")
    print(f"  Classifier Accuracy: {classifier_acc:.3f}")
    print(f"  Mean Confidence: {sam_stats.get('mean_confidence', 0):.3f}")
    print(f"  Detection Efficiency: {sam_stats.get('detection_efficiency', 0):.3f}")
    print(f"  Total Detections: {sam_stats.get('total_detections', 0)}")


def process_single_image(config: Config, image_path: Path, classifier_path: Path = None) -> None:
    """Process a single image and display results."""
    # Import SAM integration when needed
    if __name__ == '__main__' and __package__ is None:
        from src.sam_integration import FaciesNetPipeline
    else:
        from .sam_integration import FaciesNetPipeline
        
    pipeline = FaciesNetPipeline(config)
    
    # Setup pipeline
    if classifier_path is None:
        classifier_path = config.SAM_CLASSIFIER_DIR / 'trained_classifier.pkl'
    
    pipeline.setup(classifier_path)
    
    # Process image
    print(f"Processing {image_path}...")
    result = pipeline.process_single_image(
        image_path,
        min_confidence=config.MIN_CONFIDENCE_THRESHOLD,
        min_area=config.MIN_MASK_AREA
    )
    
    # Display results
    print(f"Results for {image_path.name}:")
    print(f"  Total masks generated: {result['total_masks']}")
    print(f"  Processed masks: {result['processed_masks']}")
    print(f"  Detected facies: {len(result['detected_facies'])}")
    
    if result['detected_facies']:
        print("  Detections:")
        for detection in result['detected_facies']:
            print(f"    {detection['class_name']}: {detection['confidence']:.3f} confidence")
    
    if 'processing_stats' in result:
        stats = result['processing_stats']
        print(f"  Mean confidence: {stats['mean_confidence']:.3f}")
        print(f"  Detection rate: {stats['detection_rate']:.3f}")


def train_cost_sensitive_classifier(config: Config, weight_strategy: str = "inverse_frequency") -> None:
    """Train the cost-sensitive XGBoost geological classifier."""
    output_dir = config.XGB_OUTPUT_DIR
    
    # Import XGBoost classifier
    if __name__ == '__main__' and __package__ is None:
        from src.xgb_classifier import XGBoostGeologyClassifier
    else:
        from .xgb_classifier import XGBoostGeologyClassifier
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize XGBoost classifier
    classifier = XGBoostGeologyClassifier(config)
    
    # Get training fold files (all training folds)
    fold_files = []
    for fold_num in range(1, 6):
        train_file = config.PROCESSED_COCO_DIR / f'fold{fold_num}_train.json'
        if train_file.exists():
            fold_files.append(train_file)
    
    print(f"Training cost-sensitive XGBoost classifier on {len(fold_files)} folds...")
    print(f"Weight strategy: {weight_strategy}")
    
    # Prepare training data
    print("Extracting features from training data...")
    X, y = classifier.prepare_training_data(fold_files)
    
    # Determine number of features per sample
    if len(X) == 0:
        n_features = 0
    else:
        first = X[0]
        if isinstance(first, dict):
            n_features = len(first)
        else:
            n_features = 1
    
    print(f"Extracted {len(X)} samples with {n_features} features each")
    
    # Train cost-sensitive XGBoost classifier
    print(f"Training cost-sensitive XGBoost ensemble with {weight_strategy} weighting...")
    metrics = classifier.train_cost_sensitive(X, y, weight_strategy)
    
    # Save trained classifier
    classifier_path = output_dir / f'trained_cost_sensitive_{weight_strategy}_classifier.pkl'
    classifier.save(classifier_path)
    
    # Save training metrics
    metrics_path = output_dir / f'cost_sensitive_{weight_strategy}_training_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2, default=str)
    
    # Print results
    print("=" * 70)
    print("COST-SENSITIVE TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print(f"System type: Cost-Sensitive XGBoost ({weight_strategy})")
    print(f"Original training samples: {len(X)}")
    print(f"Ensemble models: {classifier.n_ensembles}")
    print(f"Features: {n_features}")
    print(f"Weight strategy: {weight_strategy}")
    print(f"Class weights: {metrics['class_weights']}")
    print(f"Training balanced accuracy: {metrics['training_accuracy']:.3f}")
    print(f"CV balanced accuracy: {metrics['cv_mean']:.3f} (+/- {metrics['cv_std']:.3f})")
    print(f"Classifier saved to: {classifier_path}")
    print(f"Metrics saved to: {metrics_path}")


def train_focal_loss_classifier(config: Config, output_dir: Path = None, 
                               alpha: float = 0.25, gamma: float = 2.0) -> None:
    """
    Train a Focal Loss classifier for geological classification with severe class imbalance.
    
    Args:
        config: Configuration object
        output_dir: Directory to save trained model
        alpha: Focal loss alpha parameter (class weighting factor)
        gamma: Focal loss gamma parameter (focusing parameter)
    """
    if output_dir is None:
        output_dir = config.OUTPUTS_DIR / "xgb_classifier"
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize Focal Loss classifier
    classifier = FocalLossClassifier(config, alpha=alpha, gamma=gamma)
    
    # Get training fold files
    fold_files = []
    for fold_num in range(1, 6):
        train_file = config.PROCESSED_COCO_DIR / f'fold{fold_num}_train.json'
        if train_file.exists():
            fold_files.append(train_file)
    
    print(f"Training Focal Loss classifier on {len(fold_files)} folds...")
    
    # Prepare training data with augmentation
    print("Extracting features from training data (with augmentation)...")
    X, y = classifier.prepare_training_data(fold_files, augment=True)
    
    # Determine number of features per sample
    if len(X) == 0:
        n_features = 0
    else:
        first = X[0]
        if isinstance(first, dict):
            n_features = len(first)
        else:
            n_features = 1
    
    print(f"Extracted {len(X)} samples with {n_features} features each")
    
    # Train Focal Loss classifier
    print(f"Training Focal Loss classifier with alpha={alpha}, gamma={gamma}...")
    metrics = classifier.train(X, y)
    
    # Save trained classifier
    classifier_path = output_dir / f'trained_focal_loss_alpha{alpha}_gamma{gamma}_classifier.pkl'
    classifier.save(classifier_path)
    
    # Save training metrics
    metrics_path = output_dir / f'focal_loss_alpha{alpha}_gamma{gamma}_training_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2, default=str)
    
    # Print results
    print("=" * 70)
    print("FOCAL LOSS TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print(f"System type: Focal Loss Classifier")
    print(f"Original training samples: {len(X)}")
    print(f"Ensemble models: {metrics['n_models']}")
    print(f"Features: {n_features}")
    print(f"Alpha (class weighting): {alpha}")
    print(f"Gamma (focusing): {gamma}")
    print(f"Mean CV accuracy: {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")
    print(f"✅ Classifier saved to: {classifier_path}")
    print(f"📊 Training metrics saved to: {metrics_path}")


def train_binary_cascade_classifier(config: Config, output_dir: Path = None) -> None:
    """
    Train a Binary Cascade classifier for geological classification with extreme imbalance.
    
    Stage 1: Peloid vs Non-Peloid
    Stage 2: Non-Peloid -> Ooid/Intraclast/Broken ooid
    
    Args:
        config: Configuration object
        output_dir: Directory to save trained model
    """
    if output_dir is None:
        output_dir = config.OUTPUTS_DIR / "xgb_classifier"
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize Binary Cascade classifier
    classifier = BinaryCascadeClassifier(config)
    
    # Get training fold files
    fold_files = []
    for fold_num in range(1, 6):
        train_file = config.PROCESSED_COCO_DIR / f'fold{fold_num}_train.json'
        if train_file.exists():
            fold_files.append(train_file)
    
    print(f"Training Binary Cascade classifier on {len(fold_files)} folds...")
    
    # Prepare training data
    print("Extracting features from training data (with augmentation)...")
    X, y = classifier.prepare_training_data(fold_files, augment=True)
    
    # Determine number of features per sample
    if len(X) == 0:
        n_features = 0
    else:
        first = X[0]
        if isinstance(first, dict):
            n_features = len(first)
        else:
            n_features = 1
    
    print(f"Extracted {len(X)} samples with {n_features} features each")
    
    # Train Binary Cascade classifier
    print("Training Binary Cascade classifier...")
    metrics = classifier.train(X, y)
    
    # Save trained classifier
    classifier_path = output_dir / 'trained_binary_cascade_classifier.pkl'
    classifier.save(classifier_path)
    
    # Save training metrics
    metrics_path = output_dir / 'binary_cascade_training_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2, default=str)
    
    # Print results
    print("=" * 70)
    print("BINARY CASCADE TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print(f"System type: Binary Cascade Classifier")
    print(f"Original training samples: {len(X)}")
    print(f"Stage 1 models (Peloid vs Non-Peloid): {metrics['stage1_models']}")
    print(f"Stage 2 models (Non-Peloid classification): {metrics['stage2_models']}")
    print(f"Features: {n_features}")
    print(f"Stage 1 CV accuracy: {metrics['stage1_metrics']['cv_mean']:.4f} ± {metrics['stage1_metrics']['cv_std']:.4f}")
    print(f"Stage 2 CV accuracy: {metrics['stage2_metrics']['cv_mean']:.4f} ± {metrics['stage2_metrics']['cv_std']:.4f}")
    print(f"✅ Classifier saved to: {classifier_path}")
    print(f"📊 Training metrics saved to: {metrics_path}")


def train_xgboost_classifier(config: Config) -> None:
    """Train the XGBoost geological classifier."""
    output_dir = config.XGB_OUTPUT_DIR
    
    # Import XGBoost classifier
    if __name__ == '__main__' and __package__ is None:
        from src.xgb_classifier import XGBoostGeologyClassifier
    else:
        from .xgb_classifier import XGBoostGeologyClassifier
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize XGBoost classifier
    classifier = XGBoostGeologyClassifier(config)
    
    # Get training fold files (all training folds)
    fold_files = []
    for fold_num in range(1, 6):
        train_file = config.PROCESSED_COCO_DIR / f'fold{fold_num}_train.json'
        if train_file.exists():
            fold_files.append(train_file)
    
    print(f"Training XGBoost classifier on {len(fold_files)} folds...")
    
    # Prepare training data
    print("Extracting features from training data (with augmentation)...")
    X, y = classifier.prepare_training_data(fold_files, augment=True)
    
    # Determine number of features per sample
    if len(X) == 0:
        n_features = 0
    else:
        first = X[0]
        if isinstance(first, dict):
            n_features = len(first)
        else:
            n_features = 1
    
    print(f"Extracted {len(X)} samples with {n_features} features each")
    
    # Train XGBoost classifier
    print("Training XGBoost classifier...")
    metrics = classifier.train(X, y)
    
    # Save trained classifier
    classifier_path = output_dir / 'trained_xgb_classifier.pkl'
    classifier.save(classifier_path)
    
    # Save training metrics
    metrics_path = output_dir / 'xgb_training_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2, default=str)
    
    # Print results
    print("="*50)
    print("XGBOOST ENSEMBLE TRAINING COMPLETED SUCCESSFULLY")
    print("="*50)
    print(f"Original training samples: {metrics['n_samples_original']}")
    print(f"Ensemble models: {metrics['n_ensemble_models']}")
    print(f"Balanced subset size per model: {metrics['balanced_subset_size']}")
    print(f"Features: {metrics['n_features']}")
    print(f"Training balanced accuracy: {metrics['train_balanced_accuracy']:.3f}")
    print(f"CV balanced accuracy: {metrics['cv_balanced_mean']:.3f} (+/- {metrics['cv_balanced_std']:.3f})")
    print(f"Original class distribution: {metrics['original_class_distribution']}")
    print(f"XGBoost ensemble classifier saved to: {classifier_path}")
    print(f"Metrics saved to: {metrics_path}")


def train_hybrid_classifier(config: Config) -> None:
    """Train hybrid CNN+Geological classifier."""
    output_dir = config.XGB_OUTPUT_DIR
    
    # Import hybrid classifier
    if __name__ == '__main__' and __package__ is None:
        from src.hybrid_classifier import HybridGeologyClassifier, install_pytorch_if_missing
    else:
        from .hybrid_classifier import HybridGeologyClassifier, install_pytorch_if_missing
    
    # Check PyTorch availability
    if not install_pytorch_if_missing():
        print("❌ Cannot train hybrid classifier without PyTorch")
        print("Falling back to geological features only...")
        use_cnn = False
    else:
        use_cnn = True
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize hybrid classifier
    classifier = HybridGeologyClassifier(config, use_cnn=use_cnn)
    
    # Get training fold files (all training folds)
    fold_files = []
    for fold_num in range(1, 6):
        train_file = config.PROCESSED_COCO_DIR / f'fold{fold_num}_train.json'
        if train_file.exists():
            fold_files.append(train_file)
    
    system_type = "Hybrid CNN+Geological" if use_cnn else "Geological-only"
    print(f"Training {system_type} classifier on {len(fold_files)} folds...")
    
    # Prepare training data
    print("Extracting features from training data...")
    X, y = classifier.prepare_training_data(fold_files)
    
    # Determine number of features per sample
    if len(X) == 0:
        n_features = 0
    else:
        first = X[0]
        if isinstance(first, dict):
            n_features = len(first)
        else:
            n_features = 1
    
    print(f"Extracted {len(X)} samples with {n_features} features each")
    if use_cnn:
        cnn_features = n_features - 65  # Subtract geological features
        print(f"  - Geological features: 65")
        print(f"  - CNN features: {cnn_features}")
    
    # Train classifier
    print(f"Training {system_type} ensemble...")
    metrics = classifier.train(X, y)
    
    # Save trained classifier
    classifier_path = output_dir / 'trained_hybrid_classifier.pkl'
    classifier.save(classifier_path)
    
    # Save training metrics
    metrics_path = output_dir / f'hybrid_training_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2, default=str)
    
    # Print results
    print("="*60)
    print("HYBRID CLASSIFIER TRAINING COMPLETED SUCCESSFULLY")
    print("="*60)
    print(f"System type: {system_type}")
    print(f"Original training samples: {metrics['n_samples_original']}")
    print(f"Ensemble models: {metrics['n_ensemble_models']}")
    print(f"Features: {metrics['n_features']}")
    print(f"Training balanced accuracy: {metrics['train_balanced_accuracy']:.3f}")
    print(f"CV balanced accuracy: {metrics['cv_balanced_mean']:.3f} (+/- {metrics['cv_balanced_std']:.3f})")
    print(f"Hybrid classifier saved to: {classifier_path}")
    print(f"Metrics saved to: {metrics_path}")


def prepare_data(config: Config) -> None:
    """Prepare data from LabelMe annotations to COCO format with proper splits."""
    if __name__ == '__main__' and __package__ is None:
        from src.data_preparation import DataPreparator
    else:
        from .data_preparation import DataPreparator
    
    preparator = DataPreparator(config)
    summary = preparator.prepare_complete_dataset()
    
    print(f"Data preparation completed successfully")
    print(f"Summary: {summary}")


def optimize_classification_thresholds(config: Config, output_dir: Path = None) -> None:
    """Optimize classification thresholds using validation set."""
    if output_dir is None:
        output_dir = config.XGB_OUTPUT_DIR
        
    # Import XGBoost classifier directly
    if __name__ == '__main__' and __package__ is None:
        from src.xgb_classifier import XGBoostGeologyClassifier
    else:
        from .xgb_classifier import XGBoostGeologyClassifier
    
    # Load trained classifier
    classifier_path = output_dir / 'trained_xgb_classifier.pkl'
    if not classifier_path.exists():
        print(f"Error: Trained classifier not found at {classifier_path}")
        print("Please run 'python -m src.main xgb-train' first")
        return
        
    classifier = XGBoostGeologyClassifier(config)
    print(f"Loading trained classifier from {classifier_path}...")
    classifier.load(classifier_path)
    
    # Collect all validation data
    print("Loading validation sets for threshold optimization...")
    all_val_X, all_val_y = [], []
    
    for fold_num in range(1, 6):
        val_file = config.PROCESSED_COCO_DIR / f'fold{fold_num}_val.json'
        if val_file.exists():
            print(f"Processing validation fold {fold_num}...")
            with open(val_file, 'r') as f:
                coco_data = json.load(f)
            X_fold, y_fold = classifier._extract_features_from_coco(coco_data)
            all_val_X.extend(X_fold)
            all_val_y.extend(y_fold)
    
    if not all_val_X:
        print("Error: No validation data found")
        return
        
    print(f"Loaded {len(all_val_X)} validation samples")
    
    # Optimize thresholds
    print("Optimizing classification thresholds...")
    optimal_thresholds = classifier.optimize_thresholds(all_val_X, all_val_y)
    
    print("Threshold optimization completed!")
    print("Optimal thresholds:")
    for class_id, threshold in optimal_thresholds.items():
        class_name = config.CLASS_NAMES[class_id] if class_id < len(config.CLASS_NAMES) else f"Class_{class_id}"
        print(f"  {class_name}: {threshold:.3f}")
    
    # Save classifier with optimized thresholds
    classifier.save_optimized_thresholds(classifier_path)
    print(f"\n💾 Classifier updated with optimized thresholds!")
    
    # Evaluate with optimized thresholds
    print("\nEvaluating with optimized thresholds on validation set...")
    val_results = classifier.evaluate_with_thresholds(all_val_X, all_val_y, optimal_thresholds)
    
    print("Validation results with optimized thresholds:")
    print(f"Balanced accuracy: {val_results['balanced_accuracy']:.3f}")
    print(f"Macro F1: {val_results['macro_f1']:.3f}")
    print(f"Weighted F1: {val_results['weighted_f1']:.3f}")
    print("\nPer-class metrics:")
    for i, class_name in enumerate(config.CLASS_NAMES):
        if i < len(val_results['per_class_precision']):
            print(f"  {class_name}:")
            print(f"    Precision: {val_results['per_class_precision'][i]:.3f}")
            print(f"    Recall: {val_results['per_class_recall'][i]:.3f}")
            print(f"    F1-score: {val_results['per_class_f1'][i]:.3f}")
    
    # Save optimized thresholds
    thresholds_path = output_dir / 'optimized_thresholds.json'
    with open(thresholds_path, 'w') as f:
        json.dump(optimal_thresholds, f, indent=2)
    
    # Save threshold evaluation results  
    results_path = output_dir / 'threshold_optimization_results.json'
    with open(results_path, 'w') as f:
        json.dump(val_results, f, indent=2, default=str)
        
    print(f"\nOptimized thresholds saved to: {thresholds_path}")
    print(f"Evaluation results saved to: {results_path}")


def main():
    """Main command-line interface."""
    parser = argparse.ArgumentParser(description='FaciesNet Geological Classification System')
    parser.add_argument('command', choices=['prepare', 'train', 'xgb-train', 'cost-sensitive-train', 'focal-loss-train', 'binary-cascade-train', 'hybrid-train', 'optimize-thresholds', 'process', 'evaluate', 'single'],
                       help='Command to execute')
    parser.add_argument('--image', type=str, help='Path to single image (for single command)')
    parser.add_argument('--weight-strategy', choices=['inverse_frequency', 'sqrt_inverse'], 
                       default='inverse_frequency', 
                       help='Class weighting strategy for cost-sensitive training')
    parser.add_argument('--alpha', type=float, default=0.25, 
                       help='Focal loss alpha parameter (class weighting factor)')
    parser.add_argument('--gamma', type=float, default=2.0, 
                       help='Focal loss gamma parameter (focusing parameter)')
    parser.add_argument('--classifier', type=str, help='Path to trained classifier file')
    parser.add_argument('--config', type=str, help='Path to custom config directory')
    
    args = parser.parse_args()
    
    # Initialize configuration
    if args.config:
        config = Config(project_root=Path(args.config))
    else:
        config = Config()
    
    # Handle classifier path
    classifier_path = None
    if args.classifier:
        classifier_path = Path(args.classifier)
    
    # Execute command
    if args.command == 'prepare':
        prepare_data(config)
        
    elif args.command == 'train':
        train_classifier(config)
        
    elif args.command == 'cost-sensitive-train':
        train_cost_sensitive_classifier(config, args.weight_strategy)
        
    elif args.command == 'focal-loss-train':
        train_focal_loss_classifier(config, alpha=args.alpha, gamma=args.gamma)
        
    elif args.command == 'binary-cascade-train':
        train_binary_cascade_classifier(config)
        
    elif args.command == 'xgb-train':
        train_xgboost_classifier(config)
        
    elif args.command == 'hybrid-train':
        train_hybrid_classifier(config)
        
    elif args.command == 'optimize-thresholds':
        optimize_classification_thresholds(config)
        
    elif args.command == 'process':
        process_all_images(config, classifier_path)
        
    elif args.command == 'evaluate':
        evaluate_test_set(config, classifier_path)
        
    elif args.command == 'single':
        if not args.image:
            print("Error: --image required for single command")
            return
        
        image_path = Path(args.image)
        if not image_path.exists():
            print(f"Error: Image file not found: {image_path}")
            return
            
        process_single_image(config, image_path, classifier_path)


if __name__ == '__main__':
    main()