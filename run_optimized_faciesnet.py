#!/usr/bin/env python3
"""
FaciesNet - Optimized Geological Classification System
Usage script with pre-trained model and optimized thresholds.
"""

import json
import sys
from pathlib import Path
from src.config import Config
from src.xgb_classifier import XGBoostGeologyClassifier

def classify_geology(image_path: str = None):
    """
    Classify geological features using the optimized FaciesNet system.
    
    Args:
        image_path: Path to image file (optional, for demo)
    """
    print("🪨 FaciesNet - Optimized Geological Classification System")
    print("=" * 60)
    
    config = Config()
    
    # Load the trained and optimized classifier
    classifier_path = config.XGB_OUTPUT_DIR / 'trained_xgb_classifier.pkl'
    if not classifier_path.exists():
        print("❌ Error: Trained classifier not found!")
        print("Please run: python -m src.main xgb-train")
        return
    
    # Load optimized thresholds
    thresholds_path = Path('outputs/threshold_optimization_test_results.json')
    if thresholds_path.exists():
        with open(thresholds_path, 'r') as f:
            results = json.load(f)
            optimal_thresholds = {int(k): v for k, v in results['optimal_thresholds'].items()}
        print("✅ Using optimized thresholds:")
        for class_id, threshold in optimal_thresholds.items():
            class_name = config.CLASS_NAMES[class_id]
            print(f"   {class_name}: {threshold:.3f}")
    else:
        print("⚠️  Using default thresholds (0.5)")
        optimal_thresholds = {i: 0.5 for i in range(len(config.CLASS_NAMES))}
    
    # Load classifier
    classifier = XGBoostGeologyClassifier(config)
    classifier.load(classifier_path)
    
    print(f"\n📊 System Performance Summary:")
    if thresholds_path.exists():
        optimized_results = results['optimized_results']
        print(f"   Balanced Accuracy: {optimized_results['balanced_accuracy']:.1%}")
        print(f"   Macro F1 Score: {optimized_results['macro_f1']:.1%}")
        print(f"   Per-class Precision:")
        for i, class_name in enumerate(config.CLASS_NAMES):
            if i < len(optimized_results['per_class_precision']):
                prec = optimized_results['per_class_precision'][i]
                print(f"     {class_name}: {prec:.1%}")
    
    print(f"\n🔬 Feature Analysis:")
    feature_importance = classifier.get_feature_importance()
    if feature_importance:
        # Get top 5 most important features
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]
        print(f"   Top 5 Most Important Features:")
        for i, (feature, importance) in enumerate(sorted_features, 1):
            print(f"     {i}. {feature}: {importance:.3f}")
    
    # If image provided, classify it
    if image_path:
        print(f"\n🖼️  Classifying: {image_path}")
        # Note: This would require integration with SAM for mask generation
        print("   (Requires SAM integration for full pipeline)")
    
    print(f"\n✨ System Ready!")
    print(f"   Total Features: {len(feature_importance) if feature_importance else 'Unknown'}")
    print(f"   Geological Features: 11 specialized geological descriptors")
    print(f"   Ensemble Models: 10 XGBoost models with balanced sampling")
    print(f"   Data Quality: Stratified group K-fold with instance balancing")
    print(f"   Threshold Optimization: Per-class F1 score maximization")
    
    return {
        'classifier': classifier,
        'thresholds': optimal_thresholds,
        'performance': optimized_results if thresholds_path.exists() else None
    }

def show_system_info():
    """Display comprehensive system information."""
    print("\n" + "="*60)
    print("📈 FACIESNET DEVELOPMENT JOURNEY")
    print("="*60)
    
    print("🔬 Feature Engineering:")
    print("   • Started with 54 base features (LBP, color, shape, texture)")
    print("   • Added 11 geological features (roundness, boundary, internal structure)")
    print("   • Final: 65 comprehensive geological descriptors")
    
    print("\n📊 Data Quality Improvements:")
    print("   • Fixed critical instance distribution issues in CV folds")
    print("   • Implemented stratified group K-fold (prevents data leakage)")
    print("   • Balanced test set selection (9 diverse images, 491 instances)")
    
    print("\n🎯 Model Optimization:")
    print("   • XGBoost ensemble (10 models) with conservative hyperparameters")
    print("   • Balanced undersampling for each ensemble member")
    print("   • Threshold optimization using validation data")
    
    print("\n🏆 Final Performance:")
    thresholds_path = Path('outputs/threshold_optimization_test_results.json')
    if thresholds_path.exists():
        with open(thresholds_path, 'r') as f:
            results = json.load(f)
        optimized = results['optimized_results']
        default = results['default_results']
        
        print(f"   • Balanced Accuracy: {optimized['balanced_accuracy']:.1%} (was {default['balanced_accuracy']:.1%})")
        print(f"   • Macro F1: {optimized['macro_f1']:.1%} (was {default['macro_f1']:.1%})")
        print(f"   • Intraclast Precision: {optimized['per_class_precision'][1]:.1%} (was {default['per_class_precision'][1]:.1%})")
        print(f"   • Ooid Precision: {optimized['per_class_precision'][2]:.1%} (was {default['per_class_precision'][2]:.1%})")

if __name__ == '__main__':
    if len(sys.argv) > 1:
        classify_geology(sys.argv[1])
    else:
        classify_geology()
    show_system_info()