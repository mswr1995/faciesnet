"""
Utility functions for FaciesNet system.
Provides helper functions for data processing, visualization, and analysis.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Any, Tuple
import pandas as pd
from sklearn.metrics import confusion_matrix


def load_json(filepath: Path) -> Dict[str, Any]:
    """Load JSON data from file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def save_json(data: Dict[str, Any], filepath: Path) -> None:
    """Save data to JSON file."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def analyze_fold_distribution(coco_dir: Path) -> Dict[str, Any]:
    """Analyze class distribution across folds."""
    results = {}
    
    for fold_num in range(1, 6):
        train_file = coco_dir / f'fold{fold_num}_train.json'
        val_file = coco_dir / f'fold{fold_num}_val.json'
        
        if train_file.exists() and val_file.exists():
            train_data = load_json(train_file)
            val_data = load_json(val_file)
            
            train_classes = [ann['category_id'] for ann in train_data['annotations']]
            val_classes = [ann['category_id'] for ann in val_data['annotations']]
            
            results[f'fold_{fold_num}'] = {
                'train_samples': len(train_classes),
                'val_samples': len(val_classes),
                'train_distribution': dict(pd.Series(train_classes).value_counts().sort_index()),
                'val_distribution': dict(pd.Series(val_classes).value_counts().sort_index())
            }
    
    return results


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                         class_names: List[str],
                         save_path: Path = None,
                         normalize: bool = True) -> plt.Figure:
    """Plot confusion matrix.

    Normalization is done row-wise (by true label) when `normalize` is True.
    Division-by-zero is guarded so classes with zero support do not produce NaNs.
    """
    cm = confusion_matrix(y_true, y_pred)

    if normalize:
        # Row-wise normalization (per-true-label). Protect against zero rows.
        denom = cm.sum(axis=1)[:, np.newaxis]
        denom_safe = denom.copy()
        denom_safe[denom_safe == 0] = 1
        cm = cm.astype('float') / denom_safe
        cm = np.nan_to_num(cm)
        fmt = '.2f'
        title = 'Normalized Confusion Matrix'
    else:
        fmt = 'd'
        title = 'Confusion Matrix'
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return plt.gcf()


def plot_feature_importance(feature_importance: Dict[str, float], 
                          top_n: int = 20,
                          save_path: Path = None) -> plt.Figure:
    """Plot feature importance from classifier."""
    # Sort features by importance
    sorted_features = sorted(feature_importance.items(), 
                           key=lambda x: x[1], reverse=True)
    
    # Get top N features
    top_features = sorted_features[:top_n]
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 8))
    
    features, importances = zip(*top_features)
    y_pos = np.arange(len(features))
    
    bars = ax.barh(y_pos, importances)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(features)
    ax.invert_yaxis()
    ax.set_xlabel('Feature Importance')
    ax.set_title(f'Top {top_n} Feature Importances')
    
    # Add value labels on bars
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax.text(width + 0.001, bar.get_y() + bar.get_height()/2, 
                f'{width:.3f}', ha='left', va='center')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def analyze_detection_results(results_file: Path) -> Dict[str, Any]:
    """Analyze batch processing detection results."""
    results = load_json(results_file)
    
    analysis = {
        'overall_stats': results.get('summary_stats', {}),
        'per_image_stats': [],
        'confidence_distribution': [],
        'class_performance': {}
    }
    
    # Analyze per-image results
    for result in results.get('results', []):
        if 'error' not in result:
            image_stats = {
                'image_name': Path(result['image_path']).name,
                'total_masks': result['total_masks'],
                'detections': len(result['detected_facies']),
                'detection_rate': len(result['detected_facies']) / result['total_masks'] if result['total_masks'] > 0 else 0
            }
            
            if result['detected_facies']:
                confidences = [d['confidence'] for d in result['detected_facies']]
                image_stats['mean_confidence'] = np.mean(confidences)
                image_stats['min_confidence'] = np.min(confidences)
                image_stats['max_confidence'] = np.max(confidences)
                
                analysis['confidence_distribution'].extend(confidences)
            
            analysis['per_image_stats'].append(image_stats)
    
    # Calculate confidence statistics
    if analysis['confidence_distribution']:
        confs = analysis['confidence_distribution']
        analysis['confidence_stats'] = {
            'mean': np.mean(confs),
            'std': np.std(confs),
            'median': np.median(confs),
            'min': np.min(confs),
            'max': np.max(confs),
            'percentiles': {
                '25': np.percentile(confs, 25),
                '75': np.percentile(confs, 75),
                '90': np.percentile(confs, 90),
                '95': np.percentile(confs, 95)
            }
        }
    
    return analysis


def create_summary_report(config_path: Path, 
                         training_metrics_path: Path,
                         evaluation_results_path: Path,
                         batch_results_path: Path,
                         output_path: Path) -> None:
    """Create comprehensive summary report."""
    report = {
        'system_overview': {
            'model_type': 'SAM + Random Forest',
            'segmentation': 'Segment Anything Model (ViT-Base)',
            'classification': 'Random Forest with 54 geological features',
            'application': 'Carbonate facies classification'
        }
    }
    
    # Load and include training metrics
    if training_metrics_path.exists():
        training_metrics = load_json(training_metrics_path)
        report['training_performance'] = training_metrics
    
    # Load and include evaluation results
    if evaluation_results_path.exists():
        eval_results = load_json(evaluation_results_path)
        report['test_performance'] = {
            'classifier_accuracy': eval_results['classifier_performance']['accuracy'],
            'confidence_stats': {
                'mean': eval_results['classifier_performance']['confidence_mean'],
                'std': eval_results['classifier_performance']['confidence_std']
            },
            'test_samples': eval_results['classifier_performance']['n_test_samples']
        }
    
    # Load and analyze batch results
    if batch_results_path.exists():
        batch_analysis = analyze_detection_results(batch_results_path)
        report['production_performance'] = {
            'detection_efficiency': batch_analysis['overall_stats'].get('detection_efficiency', 0),
            'mean_confidence': batch_analysis['overall_stats'].get('mean_confidence', 0),
            'total_detections': batch_analysis['overall_stats'].get('total_detections', 0),
            'images_processed': len(batch_analysis['per_image_stats'])
        }
    
    # Calculate system health metrics
    if 'training_performance' in report and 'test_performance' in report:
        train_acc = report['training_performance']['train_accuracy']
        test_acc = report['test_performance']['classifier_accuracy']
        
        report['system_health'] = {
            'overfitting_check': {
                'train_accuracy': train_acc,
                'test_accuracy': test_acc,
                'accuracy_gap': train_acc - test_acc,
                'status': 'GOOD' if (train_acc - test_acc) < 0.1 else 'WARNING'
            },
            'confidence_reliability': {
                'test_confidence': report['test_performance']['confidence_stats']['mean'],
                'production_confidence': report.get('production_performance', {}).get('mean_confidence', 0),
                'status': 'GOOD' if report['test_performance']['confidence_stats']['mean'] > 0.8 else 'REVIEW'
            }
        }
    
    # Save report
    save_json(report, output_path)
    print(f"Summary report saved to {output_path}")


def validate_data_splits(coco_dir: Path) -> Dict[str, Any]:
    """Validate that data splits don't have leakage between train/test."""
    validation = {
        'splits_valid': True,
        'issues': [],
        'statistics': {}
    }
    
    # Load test set
    test_file = coco_dir / 'test_set.json'
    if not test_file.exists():
        validation['issues'].append('Test set file not found')
        return validation
    
    test_data = load_json(test_file)
    test_images = set(img['file_name'] for img in test_data['images'])
    
    # Check each fold for overlap with test set
    for fold_num in range(1, 6):
        train_file = coco_dir / f'fold{fold_num}_train.json'
        val_file = coco_dir / f'fold{fold_num}_val.json'
        
        if train_file.exists():
            train_data = load_json(train_file)
            train_images = set(img['file_name'] for img in train_data['images'])
            
            overlap = train_images.intersection(test_images)
            if overlap:
                validation['splits_valid'] = False
                validation['issues'].append(f'Fold {fold_num} training set overlaps with test set: {overlap}')
        
        if val_file.exists():
            val_data = load_json(val_file)
            val_images = set(img['file_name'] for img in val_data['images'])
            
            overlap = val_images.intersection(test_images)
            if overlap:
                validation['splits_valid'] = False
                validation['issues'].append(f'Fold {fold_num} validation set overlaps with test set: {overlap}')
    
    # Collect statistics
    fold_stats = analyze_fold_distribution(coco_dir)
    validation['statistics'] = fold_stats
    
    return validation


def verify_data_preparation_integrity(config) -> Dict[str, Any]:
    """Comprehensive verification of data preparation integrity."""
    from .data_preparation import DataPreparator
    
    preparator = DataPreparator(config)
    
    # Check if processed data exists
    coco_dir = config.PROCESSED_COCO_DIR
    splits_file = config.PROJECT_ROOT / 'data' / 'processed' / 'splits' / 'fold_splits.json'
    
    integrity_report = {
        'data_exists': {
            'coco_dir': coco_dir.exists(),
            'splits_metadata': splits_file.exists(),
            'test_set': (coco_dir / 'test_set.json').exists(),
            'full_dataset': (coco_dir / 'full_dataset.json').exists()
        },
        'fold_files_exist': {},
        'split_validation': {},
        'recommendations': []
    }
    
    # Check fold files
    for fold_num in range(1, 6):
        train_file = coco_dir / f'fold{fold_num}_train.json'
        val_file = coco_dir / f'fold{fold_num}_val.json'
        integrity_report['fold_files_exist'][f'fold_{fold_num}'] = {
            'train': train_file.exists(),
            'val': val_file.exists()
        }
    
    # Validate splits if data exists
    if integrity_report['data_exists']['coco_dir']:
        integrity_report['split_validation'] = validate_data_splits(coco_dir)
    
    # Generate recommendations
    if not all(integrity_report['data_exists'].values()):
        integrity_report['recommendations'].append('Run data preparation: python main.py prepare')
    
    if not integrity_report['split_validation'].get('splits_valid', True):
        integrity_report['recommendations'].append('Data leakage detected - regenerate splits')
    
    missing_folds = [f for f, files in integrity_report['fold_files_exist'].items() 
                     if not all(files.values())]
    if missing_folds:
        integrity_report['recommendations'].append(f'Missing fold files: {missing_folds}')
    
    return integrity_report