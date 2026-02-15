"""
Configuration module for FaciesNet system.
Centralized configuration management for all system components.
"""
from pathlib import Path
from typing import List

# Safe torch import for environments without torch
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_ROOT = PROJECT_ROOT / 'data'
RAW_DATA_DIR = DATA_ROOT / 'raw'
PROCESSED_DATA_DIR = DATA_ROOT / 'processed'
COCO_DIR = PROCESSED_DATA_DIR / 'coco'
SPLITS_DIR = PROCESSED_DATA_DIR / 'splits'
MODELS_DIR = PROJECT_ROOT / 'models'
OUTPUTS_DIR = PROJECT_ROOT / 'outputs'
SAM_CLASSIFIER_DIR = OUTPUTS_DIR / 'sam_classifier'
SAM_RESULTS_DIR = OUTPUTS_DIR / 'sam_results'

# SAM Model configuration
SAM_MODEL_TYPE = "vit_b"
SAM_CHECKPOINT_PATH = MODELS_DIR / "sam_vit_b_01ec64.pth"
SAM_CHECKPOINT_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"

# Device configuration
if TORCH_AVAILABLE:
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
else:
    DEVICE = "cpu"

# SAM parameters
SAM_CONFIG = {
    'points_per_side': 32,
    'pred_iou_thresh': 0.88,
    'stability_score_thresh': 0.95,
    'crop_n_layers': 1,
    'crop_n_points_downscale_factor': 2,
    'min_mask_region_area': 100
}

# Classification parameters
CLASSIFIER_CONFIG = {
    'n_estimators': 200,
    'max_depth': 15,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'random_state': 42,
    'n_jobs': -1
}

# Data splitting configuration
SPLIT_CONFIG = {
    'random_state': 42,        # Change this for different splits
    'test_size': 0.2,          # 20% for test set
    'cv_folds': 5,             # 5-fold cross-validation
    'stratified': True,        # Use stratified splitting
    'use_group_splitting': True  # Use improved instance-balanced group splitting
}

# Processing parameters
PROCESSING_CONFIG = {
    'confidence_threshold': 0.6,
    'min_area': 300,
    'save_results': True
}

# Feature extraction parameters
FEATURE_CONFIG = {
    'lbp_radius': 1,
    'lbp_points': 8,
    'color_histogram_bins': 8,
    'texture_histogram_bins': 10
}

# Geological class configuration
GEOLOGICAL_CLASSES = [
    'Broken ooid',
    'Intraclast', 
    'Ooid',
    'Peloid'
]

# Classes to exclude during data preparation (insufficient data for splitting)
# Reason: These classes exist in too few images to enable proper train/test splits
# - Quartz grain: 9 instances in 1 image only (impossible to split)
# - Bivalve: 4 instances in 2 images (too rare)
# - Ostracod: 28 instances, 96% concentrated in 1 image (poor distribution)
EXCLUDED_CLASSES = ['Bivalve', 'Quartz grain', 'Ostracod']

# Image exclusion configuration
EXCLUDED_IMAGES_FILE = DATA_ROOT / 'excluded_images.txt'

def get_excluded_images() -> List[str]:
    """Load list of images to exclude from training (due to magnification differences)"""
    excluded = []
    if EXCLUDED_IMAGES_FILE.exists():
        with open(EXCLUDED_IMAGES_FILE, 'r') as f:
            for line in f:
                line = line.strip()
                # Skip comments and empty lines
                if line and not line.startswith('#'):
                    excluded.append(line)
    return excluded

# Combined class management
ALL_POSSIBLE_CLASSES = GEOLOGICAL_CLASSES


class Config:
    """Centralized configuration class for FaciesNet system."""
    
    def __init__(self, project_root: Path = None):
        """Initialize configuration with optional custom project root."""
        
        # Project paths
        if project_root is None:
            self.PROJECT_ROOT = Path(__file__).parent.parent
        else:
            self.PROJECT_ROOT = Path(project_root)
            
        self.DATA_ROOT = self.PROJECT_ROOT / 'data'
        self.RAW_DATA_DIR = self.DATA_ROOT / 'raw'
        self.PROCESSED_DATA_DIR = self.DATA_ROOT / 'processed'
        self.PROCESSED_COCO_DIR = self.PROCESSED_DATA_DIR / 'coco'
        self.SPLITS_DIR = self.PROCESSED_DATA_DIR / 'splits'
        self.MODELS_DIR = self.PROJECT_ROOT / 'models'
        self.OUTPUTS_DIR = self.PROJECT_ROOT / 'outputs'
        self.SAM_CLASSIFIER_DIR = self.OUTPUTS_DIR / 'sam_classifier'
        self.SAM_RESULTS_DIR = self.OUTPUTS_DIR / 'sam_results'
        
        # SAM Model configuration
        self.SAM_MODEL_TYPE = SAM_MODEL_TYPE
        self.SAM_CHECKPOINT_PATH = self.MODELS_DIR / "sam_vit_b_01ec64.pth"
        self.SAM_CHECKPOINT_URL = SAM_CHECKPOINT_URL
        
        # Device configuration
        self.DEVICE = DEVICE
        
        # SAM parameters
        self.SAM_POINTS_PER_SIDE = SAM_CONFIG['points_per_side']
        self.SAM_PRED_IOU_THRESH = SAM_CONFIG['pred_iou_thresh']
        self.SAM_STABILITY_SCORE_THRESH = SAM_CONFIG['stability_score_thresh']
        self.SAM_CROP_N_LAYERS = SAM_CONFIG['crop_n_layers']
        self.SAM_CROP_N_POINTS_DOWNSCALE_FACTOR = SAM_CONFIG['crop_n_points_downscale_factor']
        self.SAM_MIN_MASK_REGION_AREA = SAM_CONFIG['min_mask_region_area']
        
        # Random Forest Classification parameters
        self.N_ESTIMATORS = CLASSIFIER_CONFIG['n_estimators']
        self.MAX_DEPTH = CLASSIFIER_CONFIG['max_depth']
        self.MIN_SAMPLES_SPLIT = CLASSIFIER_CONFIG['min_samples_split']
        self.MIN_SAMPLES_LEAF = CLASSIFIER_CONFIG['min_samples_leaf']
        self.RANDOM_STATE = CLASSIFIER_CONFIG['random_state']
        self.N_JOBS = CLASSIFIER_CONFIG['n_jobs']
        
        # XGBoost Classification parameters - conservative to prevent overfitting
        self.XGB_N_ESTIMATORS = 100  # Reduced trees to prevent memorization
        self.XGB_MAX_DEPTH = 3       # Shallow trees to reduce overfitting
        self.XGB_LEARNING_RATE = 0.05 # Lower learning rate for better generalization
        self.XGB_SUBSAMPLE = 0.7     # More aggressive row subsampling
        self.XGB_COLSAMPLE_BYTREE = 0.7  # More aggressive feature subsampling
        self.XGB_REG_ALPHA = 1.0     # Stronger L1 regularization
        self.XGB_REG_LAMBDA = 2.0    # Stronger L2 regularization
        self.XGB_OUTPUT_DIR = self.OUTPUTS_DIR / 'xgb_classifier'
        
        # Data splitting parameters
        self.SPLIT_RANDOM_STATE = SPLIT_CONFIG['random_state']
        self.TEST_SIZE = SPLIT_CONFIG['test_size']
        self.CV_FOLDS = SPLIT_CONFIG['cv_folds']
        self.USE_STRATIFIED = SPLIT_CONFIG['stratified']
        self.USE_GROUP_SPLITTING = SPLIT_CONFIG['use_group_splitting']
        
        # Processing parameters
        self.MIN_CONFIDENCE_THRESHOLD = PROCESSING_CONFIG['confidence_threshold']
        self.MIN_MASK_AREA = PROCESSING_CONFIG['min_area']
        self.SAVE_RESULTS = PROCESSING_CONFIG['save_results']
        
        # Feature extraction parameters
        self.LBP_RADIUS = FEATURE_CONFIG['lbp_radius']
        self.LBP_POINTS = FEATURE_CONFIG['lbp_points']
        self.COLOR_HISTOGRAM_BINS = FEATURE_CONFIG['color_histogram_bins']
        self.TEXTURE_HISTOGRAM_BINS = FEATURE_CONFIG['texture_histogram_bins']
        
        # Class configuration - SINGLE SOURCE OF TRUTH
        self.GEOLOGICAL_CLASSES = GEOLOGICAL_CLASSES.copy()
        self.EXCLUDED_CLASSES = EXCLUDED_CLASSES.copy()
        self.ALL_POSSIBLE_CLASSES = ALL_POSSIBLE_CLASSES.copy()
        
        # Active classes (what the system will actually use)
        self.CLASS_NAMES = self.GEOLOGICAL_CLASSES
        self.N_CLASSES = len(self.CLASS_NAMES)
        
        # Image exclusion configuration
        self.EXCLUDED_IMAGES_FILE = self.DATA_ROOT / 'excluded_images.txt'
        
    def get_excluded_images(self) -> List[str]:
        """Load list of images to exclude from training (due to magnification differences)"""
        excluded = []
        if self.EXCLUDED_IMAGES_FILE.exists():
            with open(self.EXCLUDED_IMAGES_FILE, 'r') as f:
                for line in f:
                    line = line.strip()
                    # Skip comments and empty lines
                    if line and not line.startswith('#'):
                        excluded.append(line)
        return excluded
        
    def add_geological_class(self, class_name: str) -> None:
        """Add a new geological class to the active classes."""
        if class_name not in self.GEOLOGICAL_CLASSES:
            self.GEOLOGICAL_CLASSES.append(class_name)
            self.CLASS_NAMES = self.GEOLOGICAL_CLASSES.copy()
            self.N_CLASSES = len(self.CLASS_NAMES)
            print(f"Added geological class: {class_name}")
    
    def remove_geological_class(self, class_name: str) -> None:
        """Remove a geological class from active classes."""
        if class_name in self.GEOLOGICAL_CLASSES:
            self.GEOLOGICAL_CLASSES.remove(class_name)
            self.CLASS_NAMES = self.GEOLOGICAL_CLASSES.copy()
            self.N_CLASSES = len(self.CLASS_NAMES)
            print(f"Removed geological class: {class_name}")
    
    def add_excluded_class(self, class_name: str) -> None:
        """Add a class to the exclusion list."""
        if class_name not in self.EXCLUDED_CLASSES:
            self.EXCLUDED_CLASSES.append(class_name)
            # Also remove from geological classes if present
            if class_name in self.GEOLOGICAL_CLASSES:
                self.remove_geological_class(class_name)
            print(f"Added to excluded classes: {class_name}")
    
    def remove_excluded_class(self, class_name: str) -> None:
        """Remove a class from the exclusion list."""
        if class_name in self.EXCLUDED_CLASSES:
            self.EXCLUDED_CLASSES.remove(class_name)
            print(f"Removed from excluded classes: {class_name}")
    
    def get_class_summary(self) -> dict:
        """Get summary of current class configuration."""
        return {
            'active_geological_classes': self.GEOLOGICAL_CLASSES,
            'excluded_classes': self.EXCLUDED_CLASSES,
            'total_active_classes': self.N_CLASSES,
            'class_names_for_training': self.CLASS_NAMES
        }
    
    def validate_configuration(self) -> dict:
        """Validate current configuration and return any issues."""
        issues = []
        
        if len(self.GEOLOGICAL_CLASSES) < 2:
            issues.append("Need at least 2 geological classes for classification")
        
        if not self.SAM_CHECKPOINT_PATH.exists():
            issues.append(f"SAM checkpoint not found: {self.SAM_CHECKPOINT_PATH}")
        
        if not self.RAW_DATA_DIR.exists():
            issues.append(f"Raw data directory not found: {self.RAW_DATA_DIR}")
        
        return {
            'valid': len(issues) == 0,
            'issues': issues,
            'config_summary': self.get_class_summary()
        }