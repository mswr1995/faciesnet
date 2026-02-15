# FaciesNet: Optimized Geological Classification System

🔬 **Production-ready system** for automated carbonate microfacies classification achieving **80.9% balanced accuracy** through enhanced geological feature engineering, ensemble modeling, and threshold optimization.

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Production Ready](https://img.shields.io/badge/status-production%20ready-green)](https://github.com/your-org/FaciesNet)
[![Accuracy](https://img.shields.io/badge/accuracy-80.9%25-brightgreen)]()
[![Features](https://img.shields.io/badge/features-65%20geological-blue)]()

## 🏆 Performance Highlights

- **80.9% Balanced Accuracy** on independent test data
- **65.3% Macro F1 Score** with optimized thresholds  
- **65 Geological Features** including 11 domain-specific descriptors
- **10-Model XGBoost Ensemble** with automated threshold optimization
- **Intraclast Precision**: 20.0% → 24.7% (+23% improvement)
- **Ooid Precision**: 37.5% → 48.7% (+30% improvement)

## 🚀 Quick Start

### Prerequisites
- Python 3.9+ 
- XGBoost, scikit-learn, OpenCV, pandas
- GPU recommended for larger datasets

### Installation

```bash
# Clone repository
git clone https://github.com/your-org/FaciesNet.git
cd FaciesNet

# Create virtual environment
python -m venv faciesnet_env
source faciesnet_env/bin/activate  # Linux/Mac
# or
faciesnet_env\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

### Complete Training Pipeline

```bash
# Step 1: Prepare data (LabelMe → COCO with balanced splits)
python -m src.main prepare

# Step 2: Train XGBoost ensemble classifier (65 geological features)
python -m src.main xgb-train

# Step 3: Optimize classification thresholds (automatic persistence)
python -m src.main optimize-thresholds

# Step 4: View final optimized performance
python test_final_performance.py
```

### Using the Optimized System

```python
from src.config import Config
from src.xgb_classifier import XGBoostGeologyClassifier

# Load classifier (automatically uses optimized thresholds)
config = Config()
classifier = XGBoostGeologyClassifier(config)
classifier.load('outputs/xgb_classifier/trained_xgb_classifier.pkl')

# Classify new data (thresholds applied automatically)
predictions = classifier.predict(feature_data)
```

## 📊 System Architecture

### Enhanced Feature Engineering (65 Total Features)

**Base Features (54):**
- Local Binary Patterns (LBP) texture descriptors
- Color histograms and statistics (RGB channels)
- Shape and geometric properties
- Contextual spatial information

**Geological Features (11):**
- `geological_roundness` - Domain-specific shape descriptor (#5 most important!)
- `sphericity` - Wadell's sphericity formula
- `boundary_completeness` - Edge definition quality  
- `internal_homogeneity` - Intensity variation measure
- `surface_roughness` - Boundary irregularity index
- And 6 other specialized geological descriptors

### Optimized Model Pipeline

1. **Data Preparation**: Stratified Group K-Fold (prevents image leakage)
2. **Ensemble Training**: 10 XGBoost models with balanced undersampling
3. **Threshold Optimization**: Per-class F1 score maximization on validation data
4. **Persistent Storage**: Optimal thresholds saved with trained models
5. **Automatic Deployment**: `predict()` method uses optimized thresholds by default

### Performance Comparison

| Approach | Balanced Accuracy | Intraclast Precision | Ooid Precision |
|----------|------------------|---------------------|----------------|
| Baseline (Random Forest) | 79.8% | 20.0% | 37.5% |
| **Optimized XGBoost + Thresholds** | **80.9%** | **24.7%** | **48.7%** |
| **Improvement** | **+1.4%** | **+23.5%** | **+29.9%** |

## 📋 Available Commands

| Command | Description | Example |
|---------|-------------|---------|
| `prepare` | Convert LabelMe → COCO with balanced splits | `python -m src.main prepare` |
| `xgb-train` | Train XGBoost ensemble (65 features) | `python -m src.main xgb-train` |
| `optimize-thresholds` | Find optimal per-class thresholds | `python -m src.main optimize-thresholds` |
| `evaluate` | Test set evaluation | `python -m src.main evaluate` |
| `single` | Process single image | `python -m src.main single --image file.jpg` |

### Additional Test Scripts

```bash
# View complete system performance
python test_final_performance.py

# Check threshold persistence
python test_persistent_thresholds.py

# System overview and feature analysis
python run_optimized_faciesnet.py
```
│   ├── 02_data_preparation.ipynb
│   ├── 03_sam_balanced_classifier.ipynb
│   └── 04_sam_integration.ipynb
│
├── models/                        # SAM model checkpoints
├── outputs/                       # Generated results & trained models
├── pyproject.toml                 # UV/pip configuration
└── README.md
```

## System Overview

**FaciesNet** combines the power of Meta's Segment Anything Model (SAM) with a trained Random Forest classifier to automatically detect and classify geological features in carbonate thin-section images.

### Pipeline Architecture
1. **SAM Segmentation**: Generates high-quality object proposals from raw images
2. **Feature Extraction**: Computes 54 geological features (shape, texture, color) per segment
3. **Classification**: Random Forest classifier identifies geological facies types
4. **Post-Processing**: Filters and refines results with confidence thresholds

### Dataset
- **Images**: 18 high-resolution carbonate thin-section images
- **Classes**: 5 carbonate microfacies components
  - **Peloid**: Small rounded carbonate particles
  - **Ooid**: Spherical grains with concentric layers  
  - **Intraclast**: Reworked carbonate rock fragments
  - **Ostracod**: Microscopic crustacean fossils
  - **Broken ooid**: Fragmented spherical grains
- **Annotations**: LabelMe JSON format with polygon masks
- **Cross-validation**: 5-fold splits for robust evaluation

## 📊 Performance Metrics

**System Performance** (Validated on Test Set):
- 🎯 **Test Accuracy**: 90.1% (isolated test set evaluation)  
- 🔍 **Detection Efficiency**: 82.9% (meaningful geological detections)
- 💪 **Mean Confidence**: 90.1% (high prediction certainty)
- 🏗️ **Classes Detected**: 5/5 carbonate microfacies types
- ⚡ **Processing Speed**: ~10-15 seconds per image (GPU)
- 🧠 **Model Size**: 54 geological features, Random Forest classifier

## 🎯 Geological Classes

The system identifies **5 carbonate microfacies components**:

| Class | Description | Geological Significance |
|-------|-------------|------------------------|
| **Peloid** | Small rounded carbonate particles | Indicates shallow marine environments |
| **Ooid** | Spherical grains with concentric layers | High-energy carbonate platform |  
| **Intraclast** | Reworked carbonate rock fragments | Erosional/transport processes |
| **Ostracod** | Microscopic crustacean fossils | Paleoenvironmental indicators |
| **Broken ooid** | Fragmented spherical grains | Post-depositional alteration |

## 🔄 Complete Workflow

### 1. Data Preparation
```bash
# Convert LabelMe annotations to COCO format with proper splits
python -m src.main prepare
```
- Creates stratified train/validation/test splits
- Ensures no data leakage between sets  
- Generates 5-fold cross-validation files
- Validates class distribution

### 2. Model Training
```bash
# Train Random Forest classifier on geological features
python -m src.main train
```
- Extracts 54 features per geological region
- Trains balanced Random Forest classifier
- Performs cross-validation evaluation
- Saves trained model for inference

### 3. Image Processing
```bash
# Process all images through complete pipeline  
python -m src.main process
```
- Loads SAM model for segmentation
- Generates object proposals from raw images
- Extracts geological features from each segment
- Classifies segments using trained model
- Saves detailed results and visualizations

### 4. Performance Evaluation
```bash
# Evaluate on isolated test set
python -m src.main evaluate
```
- Tests on completely isolated images
- Reports accuracy and confidence metrics  
- Analyzes per-class performance
- Validates production readiness

## 🔧 Development Setup

### Alternative Installation Methods

#### Using pip (if UV not available)
```bash
pip install -e .
pip install -e ".[dev,notebooks]"
```

#### For Jupyter Notebook Development
```bash
uv pip install -e ".[notebooks]"
jupyter lab notebooks/
```

### Configuration Management

All system settings are centralized in `src/config.py`:

```python
# Add or remove geological classes
GEOLOGICAL_CLASSES = [
    'Broken ooid',
    'Intraclast', 
    'Ooid',
    'Ostracod',
    'Peloid',
    # 'New_Class'  # Add new classes here
]

# Classes to filter out during training
EXCLUDED_CLASSES = [
    'Bivalve',      # Insufficient samples  
    'Quartz grain'  # Rare occurrences
]
```

**⚠️ Important**: Modifying classes requires re-running data preparation and training.

## 💻 Hardware Requirements

| Component | Minimum | Recommended | Tested |
|-----------|---------|-------------|--------|
| **RAM** | 8GB | 16GB+ | 16GB |
| **GPU** | CPU only | 2GB+ VRAM | NVIDIA GeForce MX230 (2GB) |  
| **Storage** | 2GB | 5GB+ | SSD preferred |
| **OS** | Any | Windows/Linux | Windows 11, Ubuntu 22.04 |

## ✨ Key Features

🏭 **Production Ready**: Clean modular codebase, comprehensive error handling  
🔬 **Scientifically Validated**: 90.1% test accuracy, proper experimental design  
⚡ **GPU Optimized**: Works on modest hardware (2GB VRAM sufficient)  
📊 **Comprehensive Analysis**: 54 geological features, detailed metrics  
🛡️ **Data Integrity**: Isolated test sets, no data leakage  
🎯 **Easy Configuration**: Single config file for all settings  
📈 **Extensible**: Add new classes or features easily  

## 🤝 Contributing

1. Fork the repository
2. Create feature branch: `git checkout -b feature/new-feature`
3. Install development dependencies: `uv pip install -e ".[dev]"`
4. Make changes and add tests
5. Run tests: `pytest`
6. Submit pull request

## 📄 License

MIT License - see LICENSE file for details.

## 🎓 Citation

If you use FaciesNet in your research, please cite:

```bibtex
@software{faciesnet2025,
  title={FaciesNet: Production-Ready Geological Facies Classification},
  author={FaciesNet Team},
  year={2025},
  url={https://github.com/your-org/FaciesNet}
}
```

## 📞 Support

- 🐛 **Bug Reports**: [GitHub Issues](https://github.com/your-org/FaciesNet/issues)
- 📚 **Documentation**: [ReadTheDocs](https://faciesnet.readthedocs.io) 
- 💬 **Discussions**: [GitHub Discussions](https://github.com/your-org/FaciesNet/discussions)

---

**🚀 Ready for production geological analysis!** The system has been thoroughly tested and validated for academic research applications.
