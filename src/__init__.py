"""
FaciesNet: Geological Facies Classification System

A production-ready system for automated geological facies classification
using SAM (Segment Anything Model) for segmentation and Random Forest
for classification of carbonate rock facies.
"""

__version__ = "1.0.0"

from .config import Config
from .data_preparation import DataPreparator

# Core modules that don't require heavy dependencies
__all__ = ['Config', 'DataPreparator']

# Optional imports for modules with heavy dependencies
try:
    from .features import FeatureExtractor
    __all__.append('FeatureExtractor')
except ImportError:
    pass

try:
    from .classifier import GeologyClassifier
    __all__.append('GeologyClassifier')
except ImportError:
    pass

try:
    from .sam_integration import SAMProcessor, FaciesNetPipeline
    __all__.extend(['SAMProcessor', 'FaciesNetPipeline'])
except ImportError:
    pass
