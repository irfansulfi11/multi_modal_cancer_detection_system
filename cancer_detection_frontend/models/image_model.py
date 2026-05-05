import os
import logging
from typing import Dict, List, Any, Optional, Union, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import cv2
from datetime import datetime
import json

from config import Config
from utils.image_processing import HistopathologyImageProcessor

class BreastCancerAnalyzer:
    """
    Wrapper class for breast cancer image detection model
    Provides clean interface for web application integration
    """
    
    def __init__(self):
        """Initialize the breast cancer image analyzer"""
        self.config = Config()
        self.logger = logging.getLogger(__name__)
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.image_processor = HistopathologyImageProcessor()
        
        # Model preprocessing transforms
        self.transform = transforms.Compose([
            transforms.Resize(self.config.IMAGE_INPUT_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet pretrained
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        # Load the trained model
        self._load_model()
        
        self.logger.info(f"BreastCancerAnalyzer initialized on device: {self.device}")
    
    def _load_model(self):
        """Load the trained breast cancer detection model"""
        try:
            if not os.path.exists(self.config.BREAST_MODEL_PATH):
                raise FileNotFoundError(f"Breast cancer model not found at: {self.config.BREAST_MODEL_PATH}")
            
            # Initialize ResNet50 architecture (matching your training setup)
            self.model = models.resnet50(weights=None)
            num_features = self.model.fc.in_features
            
            # Replace final layer for 3-class classification (Normal, Benign, Malignant)
            self.model.fc = nn.Linear(num_features, len(self.config.CLASS_NAMES))
            
            # Load trained weights
            state_dict = torch.load(self.config.BREAST_MODEL_PATH, map_location=self.device)
            self.model.load_state_dict(state_dict)
            
            # Move model to device and set to evaluation mode
            self.model = self.model.to(self.device)
            self.model.eval()
            
            self.logger.info(f"✅ Loaded breast cancer model from {self.config.BREAST_MODEL_PATH}")
            self.logger.info(f"Model architecture: ResNet50 with {len(self.config.CLASS_NAMES)} classes")
            
        except Exception as e:
            self.logger.error(f"Failed to load breast cancer model: {str(e)}")
            raise
    
    def analyze(self, image_path: str, return_gradcam: bool = True) -> Dict[str, Any]:
        """
        Analyze histopathology image for breast cancer detection
        
        Args:
            image_path: Path to the histopathology image
            return_gradcam: Whether to generate Grad-CAM visualization
            
        Returns:
            Dictionary with analysis results
        """
        try:
            self.logger.info(f"Starting breast cancer image analysis: {image_path}")
            
            # Validate and preprocess image
            image_validation = self._validate_image(image_path)
            if not image_validation['is_valid']:
                return self._create_error_result(image_validation['error_message'])
            
            # Load and preprocess image
            processed_tensor, image_metadata = self._preprocess_image(image_path)
            
            # Make prediction
            prediction_results = self._make_prediction(processed_tensor)
            
            # Generate tissue analysis
            tissue_analysis = self._analyze_tissue_characteristics(image_path)
            
            # Generate medical interpretation
            medical_interpretation = self._generate_medical_interpretation(
                prediction_results, tissue_analysis, image_metadata
            )
            
            # Prepare results
            results = {
                'image_path': image_path,
                'is_valid': True,
                'image_metadata': image_metadata,
                'prediction_results': prediction_results,
                'tissue_analysis': tissue_analysis,
                'medical_interpretation': medical_interpretation,
                'analysis_timestamp': datetime.now().isoformat(),
                'model_version': 'ResNet50_v1.0',
                'device_used': str(self.device)
            }
            
            # Add Grad-CAM if requested (handled by gradcam_generator.py)
            if return_gradcam:
                results['gradcam_ready'] = True
                results['gradcam_note'] = "Grad-CAM visualization will be generated separately"
            
            self.logger.info(f"Image analysis completed. Prediction: {prediction_results['predicted_class']}")
            return results
            
        except Exception as e:
            self.logger.error(f"Image analysis failed: {str(e)}")
            return self._create_error_result(str(e))
    
    def _validate_image(self, image_path: str) -> Dict[str, Any]:
        """Validate image for analysis"""
        try:
            is_valid, message = self.image_processor.preprocess_histopathology_image(
                image_path, validate_only=True
            )
            return {
                'is_valid': is_valid,
                'error_message': message if not is_valid else None
            }
        except Exception as e:
            return {
                'is_valid': False,
                'error_message': f"Image validation failed: {str(e)}"
            }
    
    def _preprocess_image(self, image_path: str) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Preprocess image for model input"""
        
        # Use the image processor for comprehensive preprocessing
        processed_tensor, metadata = self.image_processor.preprocess_histopathology_image(
            image_path, validate_only=False
        )
        
        # Ensure tensor is on correct device
        processed_tensor = processed_tensor.unsqueeze(0).to(self.device)
        
        return processed_tensor, metadata
    
    def _make_prediction(self, input_tensor: torch.Tensor) -> Dict[str, Any]:
        """Make prediction using the loaded model"""
        
        with torch.no_grad():
            # Forward pass
            logits = self.model(input_tensor)
            probabilities = F.softmax(logits, dim=1)
            
            # Convert to numpy for easier handling
            probs_array = probabilities.cpu().numpy()[0]
            predicted_class_idx = np.argmax(probs_array)
            
            # Map 3-class to 2-class for compatibility
            # Normal = 0, Benign = 1, Malignant = 2
            # Map to: Non-Cancer (Normal) = 0, Cancer (Benign + Malignant) = 1
            
            # 3-class results
            class_probabilities_3 = {
                self.config.CLASS_NAMES[i]: float(prob) 
                for i, prob in enumerate(probs_array)
            }
            
            # 2-class mapping for compatibility
            non_cancer_prob = float(probs_array[0])  # Normal
            cancer_prob = float(probs_array[1] + probs_array[2])  # Benign + Malignant
            
            # Normalize 2-class probabilities
            total_2class = non_cancer_prob + cancer_prob
            if total_2class > 0:
                non_cancer_prob_norm = non_cancer_prob / total_2class
                cancer_prob_norm = cancer_prob / total_2class
            else:
                non_cancer_prob_norm = 0.5
                cancer_prob_norm = 0.5
            
            class_probabilities_2 = {
                'Non-Cancer': non_cancer_prob_norm,
                'Cancer': cancer_prob_norm
            }
            
            # Determine final prediction
            predicted_class_3 = self.config.CLASS_NAMES[predicted_class_idx]
            predicted_class_2 = 'Cancer' if predicted_class_idx > 0 else 'Non-Cancer'
            
            # Calculate confidence
            confidence_3class = float(probs_array[predicted_class_idx])
            confidence_2class = max(non_cancer_prob_norm, cancer_prob_norm)
            
            # Determine malignancy risk
            malignancy_risk = self._assess_malignancy_risk(probs_array)
            
            results = {
                # 3-class results (detailed)
                'predicted_class': predicted_class_3,
                'predicted_index': int(predicted_class_idx),
                'class_probabilities': class_probabilities_3,
                'confidence_3class': confidence_3class,
                
                # 2-class results (for compatibility)
                'predicted_class_2class': predicted_class_2,
                'cancer_probability': cancer_prob_norm,
                'non_cancer_probability': non_cancer_prob_norm,
                'class_probabilities_2class': class_probabilities_2,
                'confidence_2class': confidence_2class,
                
                # Risk assessment
                'malignancy_risk': malignancy_risk,
                
                # Technical details
                'raw_logits': logits.cpu().numpy().tolist(),
                'softmax_scores': probs_array.tolist()
            }
            
            return results
    
    def _assess_malignancy_risk(self, probabilities: np.ndarray) -> Dict[str, Any]:
        """Assess malignancy risk based on class probabilities"""
        
        normal_prob = float(probabilities[0])
        benign_prob = float(probabilities[1])
        malignant_prob = float(probabilities[2])
        
        # Calculate risk levels
        if malignant_prob > 0.7:
            risk_level = 'Very High'
            risk_description = 'Strong indication of malignancy'
            urgency = 'Urgent'
        elif malignant_prob > 0.5:
            risk_level = 'High'
            risk_description = 'Likely malignant - requires immediate attention'
            urgency = 'High Priority'
        elif malignant_prob > 0.3 or benign_prob > 0.6:
            risk_level = 'Moderate'
            risk_description = 'Suspicious findings - further investigation needed'
            urgency = 'Standard Priority'
        elif benign_prob > 0.4:
            risk_level = 'Low-Moderate'
            risk_description = 'Benign features predominant but monitoring advised'
            urgency = 'Routine Follow-up'
        else:
            risk_level = 'Low'
            risk_description = 'Normal tissue characteristics'
            urgency = 'Routine Screening'
        
        return {
            'risk_level': risk_level,
            'risk_description': risk_description,
            'urgency': urgency,
            'malignant_probability': malignant_prob,
            'benign_probability': benign_prob,
            'normal_probability': normal_prob
        }
    
    def _analyze_tissue_characteristics(self, image_path: str) -> Dict[str, Any]:
        """Analyze tissue characteristics from the histopathology image"""
        
        try:
            # Load image for analysis
            image = Image.open(image_path).convert('RGB')
            img_array = np.array(image)
            
            # Basic tissue analysis
            tissue_analysis = {
                'staining_quality': self._assess_staining_quality(img_array),
                'cellular_density': self._estimate_cellular_density(img_array),
                'tissue_structure': self._analyze_tissue_structure(img_array),
                'color_characteristics': self._analyze_color_characteristics(img_array),
                'image_quality_score': self._calculate_image_quality_score(img_array)
            }
            
            return tissue_analysis
            
        except Exception as e:
            self.logger.warning(f"Tissue analysis failed: {str(e)}")
            return {
                'error': 'Tissue analysis unavailable',
                'message': str(e)
            }
    
    def _assess_staining_quality(self, img_array: np.ndarray) -> Dict[str, Any]:
        """Assess H&E staining quality"""
        
        # Convert to HSV for color analysis
        hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
        
        # Analyze hematoxylin (blue/purple) and eosin (pink/red) presence
        # Hematoxylin: Hue range ~100-140
        # Eosin: Hue range ~140-180 and 0-20
        
        h_channel = hsv[:, :, 0]
        s_channel = hsv[:, :, 1]
        
        # High saturation regions (well-stained areas)
        well_stained_mask = s_channel > 100
        
        # Hematoxylin regions
        hematoxylin_mask = (h_channel >= 100) & (h_channel <= 140) & well_stained_mask
        hematoxylin_ratio = np.sum(hematoxylin_mask) / img_array.size
        
        # Eosin regions
        eosin_mask = (((h_channel >= 140) & (h_channel <= 180)) | 
                     ((h_channel >= 0) & (h_channel <= 20))) & well_stained_mask
        eosin_ratio = np.sum(eosin_mask) / img_array.size
        
        # Overall staining quality
        total_stained_ratio = hematoxylin_ratio + eosin_ratio
        
        if total_stained_ratio > 0.4:
            quality = 'Excellent'
        elif total_stained_ratio > 0.25:
            quality = 'Good'
        elif total_stained_ratio > 0.15:
            quality = 'Fair'
        else:
            quality = 'Poor'
        
        return {
            'quality': quality,
            'hematoxylin_ratio': float(hematoxylin_ratio),
            'eosin_ratio': float(eosin_ratio),
            'total_stained_ratio': float(total_stained_ratio)
        }
    
    def _estimate_cellular_density(self, img_array: np.ndarray) -> Dict[str, Any]:
        """Estimate cellular density in the tissue"""
        
        # Convert to grayscale
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        # Use edge detection to estimate cellular boundaries
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        # Use local standard deviation to estimate texture complexity
        kernel = np.ones((5, 5), np.float32) / 25
        local_mean = cv2.filter2D(gray.astype(np.float32), -1, kernel)
        local_sq_mean = cv2.filter2D((gray.astype(np.float32))**2, -1, kernel)
        local_std = np.sqrt(local_sq_mean - local_mean**2)
        texture_complexity = np.mean(local_std)
        
        # Estimate density category
        if edge_density > 0.15 and texture_complexity > 30:
            density = 'High'
            description = 'Dense cellular region with complex tissue architecture'
        elif edge_density > 0.10 and texture_complexity > 20:
            density = 'Moderate'
            description = 'Moderately cellular tissue with visible structure'
        elif edge_density > 0.05:
            density = 'Low'
            description = 'Sparse cellular region'
        else:
            density = 'Very Low'
            description = 'Minimal cellular content or background tissue'
        
        return {
            'density': density,
            'description': description,
            'edge_density': float(edge_density),
            'texture_complexity': float(texture_complexity)
        }
    
    def _analyze_tissue_structure(self, img_array: np.ndarray) -> Dict[str, Any]:
        """Analyze tissue structure patterns"""
        
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        # Analyze local binary patterns for texture
        # Simplified texture analysis using local standard deviation
        kernel_size = 10
        kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size * kernel_size)
        local_mean = cv2.filter2D(gray.astype(np.float32), -1, kernel)
        local_variance = cv2.filter2D((gray.astype(np.float32))**2, -1, kernel) - local_mean**2
        
        # Calculate texture uniformity
        texture_uniformity = 1.0 / (1.0 + np.std(local_variance))
        
        # Analyze structural patterns
        if texture_uniformity > 0.7:
            structure = 'Uniform'
            description = 'Homogeneous tissue structure'
        elif texture_uniformity > 0.5:
            structure = 'Moderately Organized'
            description = 'Some structural variation present'
        elif texture_uniformity > 0.3:
            structure = 'Heterogeneous'
            description = 'Significant structural variation'
        else:
            structure = 'Highly Irregular'
            description = 'Complex, irregular tissue architecture'
        
        return {
            'structure': structure,
            'description': description,
            'texture_uniformity': float(texture_uniformity),
            'complexity_score': float(1.0 - texture_uniformity)
        }
    
    def _analyze_color_characteristics(self, img_array: np.ndarray) -> Dict[str, Any]:
        """Analyze color characteristics of the tissue"""
        
        # Calculate color statistics
        mean_rgb = np.mean(img_array, axis=(0, 1))
        std_rgb = np.std(img_array, axis=(0, 1))
        
        # Convert to HSV for better color analysis
        hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
        mean_hsv = np.mean(hsv, axis=(0, 1))
        
        # Determine predominant colors
        if mean_hsv[0] < 30 or mean_hsv[0] > 150:  # Red/Pink range
            predominant_color = 'Pink/Red (Eosin-dominant)'
        elif 90 < mean_hsv[0] < 150:  # Blue/Purple range
            predominant_color = 'Blue/Purple (Hematoxylin-dominant)'
        else:
            predominant_color = 'Mixed staining'
        
        return {
            'mean_rgb': mean_rgb.tolist(),
            'std_rgb': std_rgb.tolist(),
            'mean_hsv': mean_hsv.tolist(),
            'predominant_color': predominant_color,
            'color_diversity': float(np.mean(std_rgb))
        }
    
    def _calculate_image_quality_score(self, img_array: np.ndarray) -> float:
        """Calculate overall image quality score (0-1)"""
        
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        # Factors affecting image quality
        # 1. Sharpness (using Laplacian variance)
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        sharpness_score = min(sharpness / 500.0, 1.0)  # Normalize to 0-1
        
        # 2. Contrast
        contrast = np.std(gray)
        contrast_score = min(contrast / 50.0, 1.0)  # Normalize to 0-1
        
        # 3. Brightness (penalize too dark or too bright)
        brightness = np.mean(gray)
        brightness_score = 1.0 - abs(brightness - 128) / 128.0
        
        # 4. Color saturation (for H&E staining)
        hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
        saturation = np.mean(hsv[:, :, 1])
        saturation_score = min(saturation / 255.0, 1.0)
        
        # Weighted average
        quality_score = (
            sharpness_score * 0.3 +
            contrast_score * 0.3 +
            brightness_score * 0.2 +
            saturation_score * 0.2
        )
        
        return float(quality_score)
    
    def _generate_medical_interpretation(self, 
                                       prediction_results: Dict, 
                                       tissue_analysis: Dict,
                                       image_metadata: Dict) -> Dict[str, Any]:
        """Generate medical interpretation of the analysis results"""
        
        malignancy_risk = prediction_results['malignancy_risk']
        predicted_class = prediction_results['predicted_class']
        confidence = prediction_results['confidence_3class']
        
        # Generate recommendations based on results
        recommendations = self._get_image_recommendations(malignancy_risk, confidence)
        
        # Clinical observations
        clinical_observations = self._generate_clinical_observations(
            prediction_results, tissue_analysis
        )
        
        # Diagnostic confidence assessment
        diagnostic_confidence = self._assess_diagnostic_confidence(
            prediction_results, tissue_analysis, image_metadata
        )
        
        interpretation = {
            'risk_assessment': malignancy_risk,
            'predicted_diagnosis': predicted_class,
            'diagnostic_confidence': diagnostic_confidence,
            'recommendations': recommendations,
            'clinical_observations': clinical_observations,
            'follow_up_actions': self._get_follow_up_actions(malignancy_risk),
            'limitations': self._get_analysis_limitations()
        }
        
        return interpretation
    
    def _get_image_recommendations(self, malignancy_risk: Dict, confidence: float) -> Dict[str, Any]:
        """Get medical recommendations based on image analysis"""
        
        risk_level = malignancy_risk['risk_level']
        urgency = malignancy_risk['urgency']
        
        base_recommendations = {
            'Very High': {
                'primary': 'Immediate pathologist review required',
                'timeline': 'Within 24-48 hours',
                'additional_testing': ['Immunohistochemistry', 'Molecular profiling'],
                'specialist_referral': True
            },
            'High': {
                'primary': 'Urgent pathologist consultation recommended',
                'timeline': 'Within 3-5 days',
                'additional_testing': ['Additional tissue sections', 'IHC markers'],
                'specialist_referral': True
            },
            'Moderate': {
                'primary': 'Pathologist review advised',
                'timeline': 'Within 1-2 weeks',
                'additional_testing': ['Additional staining', 'Expert consultation'],
                'specialist_referral': False
            },
            'Low-Moderate': {
                'primary': 'Routine pathologist evaluation',
                'timeline': 'Standard workflow',
                'additional_testing': ['Standard protocol follow-up'],
                'specialist_referral': False
            },
            'Low': {
                'primary': 'Standard histopathological assessment',
                'timeline': 'Routine processing',
                'additional_testing': ['None immediately required'],
                'specialist_referral': False
            }
        }
        
        recommendations = base_recommendations.get(risk_level, base_recommendations['Low'])
        
        # Adjust based on confidence
        if confidence < 0.7:
            recommendations['confidence_note'] = 'Low confidence prediction - additional expert review strongly recommended'
        elif confidence < 0.9:
            recommendations['confidence_note'] = 'Moderate confidence - consider second opinion'
        
        recommendations['urgency_level'] = urgency
        
        return recommendations
    
    def _generate_clinical_observations(self, prediction_results: Dict, tissue_analysis: Dict) -> List[str]:
        """Generate clinical observations based on analysis"""
        
        observations = []
        
        # Primary prediction observation
        predicted_class = prediction_results['predicted_class']
        confidence = prediction_results['confidence_3class']
        observations.append(
            f"AI analysis suggests {predicted_class.lower()} tissue with {confidence*100:.1f}% confidence."
        )
        
        # Malignancy risk observation
        malignancy_risk = prediction_results['malignancy_risk']
        observations.append(
            f"Malignancy risk assessed as {malignancy_risk['risk_level'].lower()}: {malignancy_risk['risk_description']}."
        )
        
        # Tissue quality observations
        if 'staining_quality' in tissue_analysis:
            staining = tissue_analysis['staining_quality']
            observations.append(f"H&E staining quality: {staining['quality'].lower()}.")
        
        if 'cellular_density' in tissue_analysis:
            density = tissue_analysis['cellular_density']
            observations.append(f"Cellular density: {density['density'].lower()} - {density['description']}.")
        
        if 'tissue_structure' in tissue_analysis:
            structure = tissue_analysis['tissue_structure']
            observations.append(f"Tissue architecture: {structure['structure'].lower()} - {structure['description']}.")
        
        # Image quality observation
        if 'image_quality_score' in tissue_analysis:
            quality_score = tissue_analysis['image_quality_score']
            if quality_score > 0.8:
                observations.append("Excellent image quality suitable for detailed analysis.")
            elif quality_score > 0.6:
                observations.append("Good image quality adequate for analysis.")
            elif quality_score > 0.4:
                observations.append("Fair image quality - consider higher quality imaging.")
            else:
                observations.append("Poor image quality may affect analysis reliability.")
        
        return observations
    
    def _assess_diagnostic_confidence(self, prediction_results: Dict, tissue_analysis: Dict, image_metadata: Dict) -> Dict[str, Any]:
        """Assess overall diagnostic confidence"""
        
        # Base confidence from model
        model_confidence = prediction_results['confidence_3class']
        
        # Image quality factor
        image_quality = tissue_analysis.get('image_quality_score', 0.5)
        
        # Staining quality factor
        staining_quality = tissue_analysis.get('staining_quality', {}).get('quality', 'Fair')
        staining_factor = {
            'Excellent': 1.0,
            'Good': 0.9,
            'Fair': 0.7,
            'Poor': 0.5
        }.get(staining_quality, 0.5)
        
        # Overall confidence calculation
        overall_confidence = model_confidence * 0.7 + image_quality * 0.2 + staining_factor * 0.1
        
        # Determine confidence level
        if overall_confidence > 0.9:
            level = 'Very High'
            description = 'Results highly reliable for clinical decision-making'
        elif overall_confidence > 0.8:
            level = 'High'
            description = 'Results reliable with good diagnostic value'
        elif overall_confidence > 0.6:
            level = 'Moderate'
            description = 'Results useful but consider additional validation'
        else:
            level = 'Low'
            description = 'Results should be interpreted with caution'
        
        return {
            'level': level,
            'score': float(overall_confidence),
            'description': description,
            'factors': {
                'model_confidence': float(model_confidence),
                'image_quality': float(image_quality),
                'staining_quality': staining_factor
            }
        }
    
    def _get_follow_up_actions(self, malignancy_risk: Dict) -> List[str]:
        """Get follow-up actions based on risk assessment"""
        
        risk_level = malignancy_risk['risk_level']
        
        follow_up_map = {
            'Very High': [
                'Immediate tumor board discussion',
                'Additional tissue sampling if possible',
                'Staging studies initiation',
                'Patient counseling preparation'
            ],
            'High': [
                'Confirmatory pathology review',
                'Consider additional biomarker testing',
                'Multidisciplinary team consultation',
                'Treatment planning preparation'
            ],
            'Moderate': [
                'Expert pathology consultation',
                'Additional imaging correlation',
                'Short-term follow-up planning',
                'Patient monitoring protocol'
            ],
            'Low-Moderate': [
                'Routine pathology workflow',
                'Standard follow-up schedule',
                'Patient reassurance with continued monitoring'
            ],
            'Low': [
                'Standard care pathway',
                'Routine screening continuation',
                'No immediate action required'
            ]
        }
        
        return follow_up_map.get(risk_level, follow_up_map['Low'])
    
    def _get_analysis_limitations(self) -> List[str]:
        """Get analysis limitations"""
        
        limitations = [
            "AI analysis is a diagnostic aid and should not replace expert pathological evaluation",
            "Results should always be correlated with clinical findings and patient history",
            "Additional testing may be required for definitive diagnosis",
            "Image quality and staining variations can affect analysis accuracy",
            "This tool is designed for screening and triage purposes only"
        ]
        
        return limitations
    
    def _create_error_result(self, error_message: str) -> Dict[str, Any]:
        """Create error result structure"""
        return {
            'is_valid': False,
            'error_message': error_message,
            'analysis_timestamp': datetime.now().isoformat(),
            'prediction_results': None,
            'tissue_analysis': None,
            'medical_interpretation': None
        }
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model"""
        
        info = {
            'model_loaded': self.model is not None,
            'model_path': self.config.BREAST_MODEL_PATH,
            'device': str(self.device),
            'model_architecture': 'ResNet50',
            'num_classes': len(self.config.CLASS_NAMES),
            'class_names': self.config.CLASS_NAMES,
            'input_size': self.config.IMAGE_INPUT_SIZE
        }
        
        if self.model is not None:
            # Count model parameters
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            
            info.update({
                'total_parameters': total_params,
                'trainable_parameters': trainable_params,
                'model_size_mb': total_params * 4 / (1024 * 1024)  # Approximate size in MB
            })
        
        return info

# Convenience function for external use
def analyze_breast_cancer_image(image_path: str, return_gradcam: bool = True) -> Dict[str, Any]:
    """
    Convenience function for breast cancer image analysis
    
    Args:
        image_path: Path to the histopathology image
        return_gradcam: Whether to prepare for Grad-CAM visualization
        
    Returns:
        Analysis results dictionary
    """
    analyzer = BreastCancerAnalyzer()
    return analyzer.analyze(image_path, return_gradcam)

# Example usage
if __name__ == "__main__":
    # Test the breast cancer analyzer
    try:
        analyzer = BreastCancerAnalyzer()
        model_info = analyzer.get_model_info()
        print("Model Info:", model_info)
        
        # Test image path (replace with actual test image)
        test_image_path = "test_histopathology_image.png"
        
        if os.path.exists(test_image_path):
            results = analyzer.analyze(test_image_path)
            
            if results['is_valid']:
                print(f"\nAnalysis Results:")
                print(f"Prediction: {results['prediction_results']['predicted_class']}")
                print(f"Confidence: {results['prediction_results']['confidence_3class']:.3f}")
                print(f"Malignancy Risk: {results['prediction_results']['malignancy_risk']['risk_level']}")
                print(f"Risk Description: {results['prediction_results']['malignancy_risk']['risk_description']}")
                
                # Tissue analysis summary
                if 'tissue_analysis' in results and results['tissue_analysis']:
                    tissue = results['tissue_analysis']
                    if 'staining_quality' in tissue:
                        print(f"Staining Quality: {tissue['staining_quality']['quality']}")
                    if 'cellular_density' in tissue:
                        print(f"Cellular Density: {tissue['cellular_density']['density']}")
                
                # Medical interpretation
                medical = results['medical_interpretation']
                print(f"Diagnostic Confidence: {medical['diagnostic_confidence']['level']}")
                print(f"Recommendations: {medical['recommendations']['primary']}")
                
            else:
                print(f"Analysis failed: {results['error_message']}")
        else:
            print(f"Test image not found: {test_image_path}")
            print("Place a histopathology image file to test the analysis functionality.")
        
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure your trained model file exists at the configured path.")