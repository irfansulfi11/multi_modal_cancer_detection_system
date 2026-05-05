import os
import logging
from typing import Tuple, Dict, Any, Optional, Union
import numpy as np
import cv2
from PIL import Image, ImageEnhance, ImageFilter, ExifTags
import torch
from torchvision import transforms
import matplotlib.pyplot as plt
import seaborn as sns
from skimage.metrics import structural_similarity as ssim
from config import Config

class HistopathologyImageProcessor:
    """
    Advanced image processor for histopathology images
    Handles preprocessing, validation, enhancement, and preparation for ML models
    """
    
    def __init__(self):
        self.config = Config()
        self.logger = logging.getLogger(__name__)
        
        # Define standard transforms for model input
        self.model_transform = transforms.Compose([
            transforms.Resize(self.config.IMAGE_INPUT_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet pretrained means
                std=[0.229, 0.224, 0.225]    # ImageNet pretrained stds
            )
        ])
        
        # Validation parameters
        self.min_resolution = (100, 100)
        self.max_resolution = (4000, 4000)
        self.min_file_size = 1024  # 1KB
        self.max_file_size = 50 * 1024 * 1024  # 50MB
        
        # Image quality thresholds
        self.blur_threshold = 100.0
        self.brightness_range = (20, 235)
        self.contrast_threshold = 30.0

    def preprocess_histopathology_image(self, image_path: str, validate_only: bool = False) -> Union[Tuple[bool, str], Tuple[torch.Tensor, Dict[str, Any]]]:
        """
        Main preprocessing function for histopathology images
        
        Args:
            image_path: Path to the image file
            validate_only: If True, only validate without full processing
            
        Returns:
            If validate_only: (is_valid, message)
            If full processing: (processed_tensor, metadata)
        """
        try:
            self.logger.info(f"Processing histopathology image: {image_path}")
            
            # Basic file validation
            if not os.path.exists(image_path):
                return (False, f"Image file not found: {image_path}") if validate_only else None
            
            file_size = os.path.getsize(image_path)
            if file_size < self.min_file_size:
                return (False, "Image file too small") if validate_only else None
            if file_size > self.max_file_size:
                return (False, "Image file too large") if validate_only else None
            
            # Load and validate image
            try:
                image = Image.open(image_path)
                # Handle EXIF orientation
                image = self._fix_image_orientation(image)
                # Convert to RGB if needed
                if image.mode != 'RGB':
                    image = image.convert('RGB')
            except Exception as e:
                return (False, f"Cannot load image: {str(e)}") if validate_only else None
            
            # Check image dimensions
            width, height = image.size
            if width < self.min_resolution[0] or height < self.min_resolution[1]:
                return (False, f"Image resolution too low: {width}x{height}") if validate_only else None
            if width > self.max_resolution[0] or height > self.max_resolution[1]:
                return (False, f"Image resolution too high: {width}x{height}") if validate_only else None
            
            # Validate image quality
            quality_results = self._assess_image_quality(image)
            
            # CRITICAL CHECK FOR NAN: Ensure no metrics are NaN before proceeding
            # This handles potential numerical errors encountered during quality checks
            if any(np.isnan(v) for v in quality_results['metrics'].values() if isinstance(v, (float, int))):
                 quality_results['issues'].append('Numerical instability detected in quality metrics (NaN)')
                 quality_results['is_acceptable'] = False

            if not quality_results['is_acceptable']:
                message = f"Image quality issues: {', '.join(quality_results['issues'])}"
                return (False, message) if validate_only else None
            
            if validate_only:
                return (True, "Image validation passed")
            
            # Full preprocessing pipeline
            processed_image, metadata = self._full_preprocessing_pipeline(image, image_path, quality_results)
            
            return processed_image, metadata
            
        except Exception as e:
            self.logger.error(f"Error processing image {image_path}: {str(e)}")
            if validate_only:
                return (False, f"Processing error: {str(e)}")
            else:
                raise

    def _fix_image_orientation(self, image: Image.Image) -> Image.Image:
        """Fix image orientation based on EXIF data"""
        try:
            # Get EXIF data
            if hasattr(image, '_getexif') and image._getexif() is not None:
                exif = dict(image._getexif().items())
                
                # Find orientation tag
                orientation_key = None
                for tag, value in ExifTags.TAGS.items():
                    if value == 'Orientation':
                        orientation_key = tag
                        break
                
                if orientation_key and orientation_key in exif:
                    orientation = exif[orientation_key]
                    
                    # Apply rotation based on orientation
                    if orientation == 3:
                        image = image.rotate(180, expand=True)
                    elif orientation == 6:
                        image = image.rotate(270, expand=True)
                    elif orientation == 8:
                        image = image.rotate(90, expand=True)
                        
        except Exception as e:
            self.logger.warning(f"Could not process EXIF orientation: {str(e)}")
        
        return image

    def _assess_image_quality(self, image: Image.Image) -> Dict[str, Any]:
        """Assess image quality for histopathology analysis"""
        quality_results = {
            'is_acceptable': True,
            'issues': [],
            'metrics': {}
        }
        
        # Convert to numpy array for analysis
        img_array = np.array(image)
        
        # Check if image is too dark or bright
        brightness = np.mean(img_array)
        quality_results['metrics']['brightness'] = brightness
        
        if brightness < self.brightness_range[0]:
            quality_results['issues'].append('Image too dark')
            quality_results['is_acceptable'] = False
        elif brightness > self.brightness_range[1]:
            quality_results['issues'].append('Image too bright')
            quality_results['is_acceptable'] = False
        
        # Check contrast
        contrast = np.std(img_array)
        quality_results['metrics']['contrast'] = contrast
        
        if contrast < self.contrast_threshold:
            quality_results['issues'].append('Low contrast')
            quality_results['is_acceptable'] = False
        
        # Check for blur using Laplacian variance
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        blur_metric = cv2.Laplacian(gray, cv2.CV_64F).var()
        quality_results['metrics']['blur_metric'] = blur_metric
        
        if blur_metric < self.blur_threshold:
            quality_results['issues'].append('Image appears blurry')
            quality_results['is_acceptable'] = False
        
        # Check for proper histopathology characteristics
        hist_quality = self._check_histopathology_characteristics(img_array)
        quality_results['metrics'].update(hist_quality['metrics'])
        
        if not hist_quality['is_histopathology_like']:
            quality_results['issues'].extend(hist_quality['issues'])
            quality_results['is_acceptable'] = False
        
        return quality_results

    def _check_histopathology_characteristics(self, img_array: np.ndarray) -> Dict[str, Any]:
        """Check if image has characteristics typical of histopathology images"""
        hist_results = {
            'is_histopathology_like': True,
            'issues': [],
            'metrics': {}
        }
        
        # Analyze color distribution
        # Histopathology images typically have specific color patterns
        hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
        
        # Check for presence of typical histopathology colors (pinks, purples, blues)
        hue_histogram = cv2.calcHist([hsv], [0], None, [180], [0, 180])
        
        # Typical hue ranges for H&E staining:
        # Hematoxylin (blue/purple): 100-140
        # Eosin (pink/red): 140-180, 0-20
        
        blue_purple_region = np.sum(hue_histogram[100:140])
        pink_red_region = np.sum(hue_histogram[140:180]) + np.sum(hue_histogram[0:20])
        total_pixels = img_array.shape[0] * img_array.shape[1]
        
        hist_results['metrics']['blue_purple_ratio'] = blue_purple_region / total_pixels
        hist_results['metrics']['pink_red_ratio'] = pink_red_region / total_pixels
        
        # Check if image has reasonable color distribution for histopathology
        if (blue_purple_region + pink_red_region) < total_pixels * 0.3:
            hist_results['issues'].append('Unusual color distribution for histopathology')
            hist_results['is_histopathology_like'] = False
        
        # Check for artifacts (very uniform regions that might indicate scanning issues)
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        # Calculate local standard deviation to find uniform regions
        kernel = np.ones((10, 10), np.float32) / 100
        local_mean = cv2.filter2D(gray.astype(np.float32), -1, kernel)
        local_sq_mean = cv2.filter2D((gray.astype(np.float32))**2, -1, kernel)
        
        # FIX: Clamp the term inside the square root to prevent negative values due to floating-point imprecision
        # This prevents NaN values from propagating
        variance_clamped = np.maximum(0, local_sq_mean - local_mean**2)
        local_std = np.sqrt(variance_clamped)
        
        uniform_pixels = np.sum(local_std < 5)  # Very low standard deviation
        uniform_ratio = uniform_pixels / total_pixels
        hist_results['metrics']['uniform_region_ratio'] = uniform_ratio
        
        if uniform_ratio > 0.5:  # More than 50% uniform regions
            hist_results['issues'].append('Too many uniform regions (possible scanning artifact)')
            hist_results['is_histopathology_like'] = False
        
        return hist_results

    def _full_preprocessing_pipeline(self, image: Image.Image, image_path: str, quality_results: Dict) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Complete preprocessing pipeline for model input"""
        
        # Store original image info
        original_size = image.size
        
        # Apply image enhancements if needed
        enhanced_image = self._enhance_image(image, quality_results)
        
        # Apply model-specific transforms
        processed_tensor = self.model_transform(enhanced_image)
        
        # Generate metadata
        metadata = {
            'original_path': image_path,
            'original_size': original_size,
            'processed_size': self.config.IMAGE_INPUT_SIZE,
            'quality_metrics': quality_results['metrics'],
            'enhancement_applied': enhanced_image != image,
            'preprocessing_timestamp': str(np.datetime64('now')),
            'tensor_shape': processed_tensor.shape,
            'tensor_dtype': str(processed_tensor.dtype)
        }
        
        return processed_tensor, metadata

    def _enhance_image(self, image: Image.Image, quality_results: Dict) -> Image.Image:
        """Apply image enhancements based on quality assessment"""
        enhanced_image = image.copy()
        
        # Enhance contrast if low
        if quality_results['metrics']['contrast'] < self.contrast_threshold * 1.5:
            enhancer = ImageEnhance.Contrast(enhanced_image)
            enhanced_image = enhancer.enhance(1.2)  # Increase contrast by 20%
            self.logger.info("Applied contrast enhancement")
        
        # Adjust brightness if needed
        brightness = quality_results['metrics']['brightness']
        if brightness < self.brightness_range[0] + 20:
            enhancer = ImageEnhance.Brightness(enhanced_image)
            enhanced_image = enhancer.enhance(1.1)  # Increase brightness by 10%
            self.logger.info("Applied brightness enhancement")
        elif brightness > self.brightness_range[1] - 20:
            enhancer = ImageEnhance.Brightness(enhanced_image)
            enhanced_image = enhancer.enhance(0.9)  # Decrease brightness by 10%
            self.logger.info("Applied brightness reduction")
        
        # Apply slight sharpening if blur detected
        if quality_results['metrics']['blur_metric'] < self.blur_threshold * 1.5:
            enhanced_image = enhanced_image.filter(ImageFilter.SHARPEN)
            self.logger.info("Applied sharpening filter")
        
        return enhanced_image

    def generate_image_analysis_report(self, image_path: str, save_path: Optional[str] = None) -> Dict[str, Any]:
        """Generate comprehensive image analysis report"""
        try:
            # Process image
            is_valid, message = self.preprocess_histopathology_image(image_path, validate_only=True)
            
            if not is_valid:
                return {
                    'image_path': image_path,
                    'is_valid': False,
                    'error_message': message,
                    'timestamp': str(np.datetime64('now'))
                }
            
            # Get full processing results
            processed_tensor, metadata = self.preprocess_histopathology_image(image_path, validate_only=False)
            
            # Load original image for analysis
            original_image = Image.open(image_path)
            if original_image.mode != 'RGB':
                original_image = original_image.convert('RGB')
            
            # Generate analysis plots
            analysis_plots = self._generate_analysis_plots(original_image)
            
            # Create comprehensive report
            report = {
                'image_path': image_path,
                'is_valid': True,
                'metadata': metadata,
                'analysis_plots': analysis_plots,
                'recommendations': self._generate_image_recommendations(metadata),
                'timestamp': str(np.datetime64('now'))
            }
            
            # Save report if path provided
            if save_path:
                self._save_analysis_report(report, save_path)
            
            # CLEANUP: Remove temporary plot file
            if 'analysis_plot_path' in analysis_plots and os.path.exists(analysis_plots['analysis_plot_path']):
                os.remove(analysis_plots['analysis_plot_path'])
            
            return report
            
        except Exception as e:
            self.logger.error(f"Error generating analysis report: {str(e)}")
            return {
                'image_path': image_path,
                'is_valid': False,
                'error_message': str(e),
                'timestamp': str(np.datetime64('now'))
            }

    def _generate_analysis_plots(self, image: Image.Image) -> Dict[str, str]:
        """Generate analysis plots for the image"""
        img_array = np.array(image)
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('Histopathology Image Analysis', fontsize=16)
        
        # Original image
        axes[0, 0].imshow(img_array)
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        
        # Color channels
        for i, (channel, color) in enumerate(zip(['Red', 'Green', 'Blue'], ['red', 'green', 'blue'])):
            axes[0, i+1].hist(img_array[:, :, i].flatten(), bins=50, color=color, alpha=0.7)
            axes[0, i+1].set_title(f'{channel} Channel Histogram')
            axes[0, i+1].set_xlabel('Intensity')
            axes[0, i+1].set_ylabel('Frequency')
        
        # HSV analysis
        hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
        axes[1, 0].hist(hsv[:, :, 0].flatten(), bins=50, color='purple', alpha=0.7)
        axes[1, 0].set_title('Hue Distribution')
        axes[1, 0].set_xlabel('Hue')
        axes[1, 0].set_ylabel('Frequency')
        
        # Saturation and Value
        axes[1, 1].hist(hsv[:, :, 1].flatten(), bins=50, color='orange', alpha=0.7)
        axes[1, 1].set_title('Saturation Distribution')
        axes[1, 1].set_xlabel('Saturation')
        axes[1, 1].set_ylabel('Frequency')
        
        axes[1, 2].hist(hsv[:, :, 2].flatten(), bins=50, color='gray', alpha=0.7)
        axes[1, 2].set_title('Value (Brightness) Distribution')
        axes[1, 2].set_xlabel('Value')
        axes[1, 2].set_ylabel('Frequency')
        
        plt.tight_layout()
        
        # Save plot
        plot_path = f"temp_analysis_plot_{np.random.randint(1000, 9999)}.png"
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close() # CRITICAL: Ensure figure is closed
        
        return {'analysis_plot_path': plot_path}

    def _generate_image_recommendations(self, metadata: Dict) -> Dict[str, Any]:
        """Generate recommendations based on image analysis"""
        recommendations = {
            'overall_quality': 'Good',
            'suitability_for_analysis': 'Suitable',
            'recommendations': [],
            'confidence_score': 0.8
        }
        
        quality_metrics = metadata['quality_metrics']
        
        # Assess overall quality
        issues_count = 0
        
        if quality_metrics.get('blur_metric', 200) < self.blur_threshold:
            recommendations['recommendations'].append('Consider using a sharper image for better analysis')
            issues_count += 1
        
        if quality_metrics.get('contrast', 50) < self.contrast_threshold:
            recommendations['recommendations'].append('Image has low contrast - results may be less reliable')
            issues_count += 1
        
        brightness = quality_metrics.get('brightness', 128)
        if brightness < self.brightness_range[0] or brightness > self.brightness_range[1]:
            recommendations['recommendations'].append('Image brightness is suboptimal')
            issues_count += 1
        
        # Adjust overall assessment
        if issues_count == 0:
            recommendations['overall_quality'] = 'Excellent'
            recommendations['confidence_score'] = 0.95
        elif issues_count == 1:
            recommendations['overall_quality'] = 'Good'
            recommendations['confidence_score'] = 0.85
        elif issues_count == 2:
            recommendations['overall_quality'] = 'Fair'
            recommendations['confidence_score'] = 0.70
        else:
            recommendations['overall_quality'] = 'Poor'
            recommendations['suitability_for_analysis'] = 'May not be suitable'
            recommendations['confidence_score'] = 0.50
        
        if not recommendations['recommendations']:
            recommendations['recommendations'].append('Image quality is suitable for analysis')
        
        return recommendations

    def _save_analysis_report(self, report: Dict, save_path: str):
        """Save analysis report to file"""
        import json
        with open(save_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)

# Convenience function for external use
def preprocess_histopathology_image(image_path: str, validate_only: bool = False):
    """
    Convenience function to preprocess histopathology images
    """
    processor = HistopathologyImageProcessor()
    return processor.preprocess_histopathology_image(image_path, validate_only)

# Add this to utils/image_processing.py:
def enhance_contrast(image_path: str) -> str:
    """
    Enhances the contrast of a histopathology image using CLAHE.
    Saves the enhanced image back to the same path.
    """
    try:
        # Read image
        img = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Unable to read image: {image_path}")

        # Convert to LAB color space
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

        # Split channels
        l, a, b = cv2.split(lab)

        # Apply CLAHE to L-channel
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)

        # Merge channels back
        limg = cv2.merge((cl, a, b))

        # Convert back to BGR
        enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

        # Overwrite file with enhanced image
        cv2.imwrite(image_path, enhanced)

        logging.info(f"✅ Contrast enhanced for: {image_path}")
        return image_path

    except Exception as e:
        logging.error(f"❌ Failed to enhance contrast for {image_path}: {e}")
        return image_path

# Example usage and testing
if __name__ == "__main__":
    # Test the image processor
    test_image_path = "sample_histopathology_image.png"
    
    if os.path.exists(test_image_path):
        try:
            processor = HistopathologyImageProcessor()
            
            # Validate image
            is_valid, message = processor.preprocess_histopathology_image(test_image_path, validate_only=True)
            print(f"Image validation: {is_valid} - {message}")
            
            if is_valid:
                # Full processing
                processed_tensor, metadata = processor.preprocess_histopathology_image(test_image_path, validate_only=False)
                print(f"Processed tensor shape: {processed_tensor.shape}")
                print(f"Original size: {metadata['original_size']}")
                print(f"Quality metrics: {metadata['quality_metrics']}")
                
                # Generate analysis report
                report = processor.generate_image_analysis_report(test_image_path)
                print(f"Analysis report generated: {report['recommendations']['overall_quality']}")
            
        except Exception as e:
            print(f"Error: {e}")
    else:
        print(f"Test image not found: {test_image_path}")
        print("Place a histopathology image file to test the processing functionality.")