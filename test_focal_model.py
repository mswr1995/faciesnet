"""Test the trained Focal Loss model on the hold-out test set."""
import json
from pathlib import Path
from src.config import Config
from src.focal_loss_classifier import FocalLossClassifier

def test_focal_model():
    """Test the trained Focal Loss classifier on held-out test data."""
    print("🧪 Testing Focal Loss Model")
    print("=" * 60)
    
    config = Config()
    
    # Load classifier
    model_path = config.XGB_OUTPUT_DIR / 'trained_focal_loss_alpha0.25_gamma2.0_classifier.pkl'
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        return
    
    classifier = FocalLossClassifier(config, alpha=0.25, gamma=2.0)
    classifier.load(model_path)
    
    # Load test data
    test_file = config.PROCESSED_COCO_DIR / 'test_set.json'
    if not test_file.exists():
        print(f"❌ Test file not found: {test_file}")
        return
    
    print(f"\n📁 Loading test data from {test_file.name}...")
    X_test, y_test = classifier.prepare_training_data([test_file], augment=False)
    
    print(f"Test samples: {len(X_test)}")
    
    # Evaluate
    print("\n🎯 Evaluating on test set...")
    results = classifier.evaluate(X_test, y_test)
    
    # Check which classes are present in test set
    unique_classes = sorted(set(y_test))
    present_classes = [config.CLASS_NAMES[i] for i in unique_classes]
    print(f"Classes in test set: {present_classes}")
    
    # Print results
    print("\n" + "=" * 60)
    print("📊 TEST RESULTS")
    print("=" * 60)
    print(f"Balanced Accuracy: {results['balanced_accuracy']:.4f}")
    print(f"\nPer-class metrics:")
    print("-" * 60)
    
    report = results['classification_report']
    for class_name in config.CLASS_NAMES:
        if class_name in report:
            metrics = report[class_name]
            print(f"\n{class_name}:")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall:    {metrics['recall']:.4f}")
            print(f"  F1-score:  {metrics['f1-score']:.4f}")
            print(f"  Support:   {metrics['support']}")
    
    print("\n" + "=" * 60)
    print(f"Macro avg F1: {report['macro avg']['f1-score']:.4f}")
    print(f"Weighted avg F1: {report['weighted avg']['f1-score']:.4f}")
    print("=" * 60)
    
    # Save results
    output_file = config.XGB_OUTPUT_DIR / 'focal_loss_test_results.json'
    save_results = {
        'balanced_accuracy': results['balanced_accuracy'],
        'classification_report': report,
        'model_config': {
            'alpha': classifier.alpha,
            'gamma': classifier.gamma,
            'n_models': len(classifier.ensemble_models),
            'n_features': len(classifier.feature_names)
        }
    }
    
    with open(output_file, 'w') as f:
        json.dump(save_results, f, indent=2)
    
    print(f"\n💾 Results saved to {output_file}")

if __name__ == '__main__':
    test_focal_model()
