"""
Cancer Detection Models Package

This package contains the model wrappers for the multi-modal cancer detection system.
It provides clean interfaces for blood test analysis, histopathology image analysis,
and multi-modal fusion capabilities.
"""

from .blood_model import BloodTestAnalyzer, analyze_blood_test
from .image_model import BreastCancerAnalyzer, analyze_breast_cancer_image
from .fusion_model import MultiModalFusion

__version__ = "1.0.0"
__author__ = "Cancer Detection System"
__description__ = "Multi-modal cancer detection model wrappers"

# Export main classes and convenience functions
__all__ = [
    # Main analyzer classes
    'BloodTestAnalyzer',
    'BreastCancerAnalyzer', 
    'MultiModalFusion',
    
    # Convenience functions
    'analyze_blood_test',
    'analyze_breast_cancer_image',
    
    # Package info
    '__version__',
    '__author__',
    '__description__'
]

# Package-level functions for easy access
def get_package_info():
    """Get information about the models package"""
    return {
        'version': __version__,
        'author': __author__,
        'description': __description__,
        'available_models': [
            'BloodTestAnalyzer - Blood test cancer detection',
            'BreastCancerAnalyzer - Histopathology image analysis', 
            'MultiModalFusion - Combined multi-modal analysis'
        ]
    }

def create_fusion_system():
    """Create a new multi-modal fusion system instance"""
    return MultiModalFusion()

def create_blood_analyzer():
    """Create a new blood test analyzer instance"""
    return BloodTestAnalyzer()

def create_image_analyzer():
    """Create a new breast cancer image analyzer instance""" 
    return BreastCancerAnalyzer()