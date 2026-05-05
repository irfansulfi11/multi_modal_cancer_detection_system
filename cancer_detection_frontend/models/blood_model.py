import os
import logging
from typing import Dict, List, Any, Optional, Union, Tuple
import pandas as pd
import numpy as np
import joblib
import shap
from datetime import datetime
import warnings

from config import Config

warnings.filterwarnings('ignore')

class BloodTestAnalyzer:
    """
    Wrapper class for blood test cancer detection model
    Provides clean interface for web application integration
    """
    
    def __init__(self):
        """Initialize the blood test analyzer"""
        self.config = Config()
        self.logger = logging.getLogger(__name__)
        self.model = None
        self.shap_explainer = None
        self.training_data = None
        self.model_features = self.config.BLOOD_TEST_FEATURES.copy()
        
        # Remove target feature if present
        if 'is_cancer_encoded' in self.model_features:
            self.model_features.remove('is_cancer_encoded')
        
        # Load model and setup explainer
        self._load_model()
        self._setup_shap_explainer()
        
        self.logger.info("BloodTestAnalyzer initialized successfully")
    
    def _load_model(self):
        """Load the trained blood test model"""
        try:
            if not os.path.exists(self.config.BLOOD_MODEL_PATH):
                raise FileNotFoundError(f"Blood model not found at: {self.config.BLOOD_MODEL_PATH}")
            
            self.model = joblib.load(self.config.BLOOD_MODEL_PATH)
            self.logger.info(f"✅ Loaded blood test model from {self.config.BLOOD_MODEL_PATH}")
            
            # Log model information
            if hasattr(self.model, '__class__'):
                self.logger.info(f"Model type: {self.model.__class__.__name__}")
            if hasattr(self.model, 'n_estimators'):
                self.logger.info(f"Number of estimators: {self.model.n_estimators}")
                
        except Exception as e:
            self.logger.error(f"Failed to load blood model: {str(e)}")
            raise
    
    def _setup_shap_explainer(self):
        """Setup SHAP explainer for feature importance analysis"""
        try:
            # Load training data for SHAP background
            if os.path.exists(self.config.TRAINING_DATA_PATH):
                self.training_data = pd.read_csv(self.config.TRAINING_DATA_PATH)
                
                # Remove non-feature columns
                columns_to_remove = ['is_cancer_encoded', 'is_cancer', 'cancer_type', 'source']
                for col in columns_to_remove:
                    if col in self.training_data.columns:
                        self.training_data = self.training_data.drop(columns=[col])
                
                # Ensure we have the right features
                available_features = [f for f in self.model_features if f in self.training_data.columns]
                self.training_data = self.training_data[available_features]
                
                # Initialize SHAP explainer
                self.shap_explainer = shap.TreeExplainer(self.model)
                self.logger.info("✅ SHAP explainer initialized")
            else:
                self.logger.warning(f"Training data not found at: {self.config.TRAINING_DATA_PATH}")
                self.logger.warning("SHAP explanations will not be available")
                
        except Exception as e:
            self.logger.warning(f"Failed to setup SHAP explainer: {str(e)}")
            self.shap_explainer = None
    
    def analyze(self, blood_values: Dict[str, float], mode: str = 'cbc') -> Dict[str, Any]:
        """
        Analyze blood test values for cancer prediction
        
        Args:
            blood_values: Dictionary of blood parameter values
            mode: Analysis mode ('cbc' for basic, 'advanced' for full panel)
            
        Returns:
            Dictionary with analysis results
        """
        try:
            self.logger.info(f"Starting blood test analysis in {mode} mode")
            
            # Prepare input data
            processed_data = self._prepare_input_data(blood_values, mode)
            
            # Make prediction
            prediction_results = self._make_prediction(processed_data)
            
            # Generate feature importance
            feature_importance = self._generate_feature_importance(processed_data)
            
            # Generate medical interpretation
            medical_interpretation = self._generate_medical_interpretation(
                prediction_results, feature_importance, blood_values, mode
            )
            
            # Compile results
            results = {
                'analysis_mode': mode,
                'input_values': blood_values,
                'processed_values': processed_data.iloc[0].to_dict(),
                'prediction_results': prediction_results,
                'feature_importance': feature_importance,
                'medical_interpretation': medical_interpretation,
                'analysis_timestamp': datetime.now().isoformat(),
                'model_version': 'v1.0',
                'confidence_level': self._determine_confidence_level(prediction_results)
            }
            
            self.logger.info(f"Blood analysis completed. Prediction: {prediction_results['predicted_class']}")
            return results
            
        except Exception as e:
            self.logger.error(f"Blood analysis failed: {str(e)}")
            raise
    
    def _prepare_input_data(self, blood_values: Dict[str, float], mode: str) -> pd.DataFrame:
        """Prepare input data for model prediction"""
        
        # Initialize with default values
        processed_values = {}
        
        # Handle different modes
        if mode == 'cbc':
            # Basic CBC parameters
            cbc_features = self.config.CBC_FEATURES
            for feature in cbc_features:
                processed_values[feature] = blood_values.get(feature, np.nan)
            
            # Set tumor markers and advanced features to 0 (not available in CBC mode)
            for feature in self.config.TUMOR_MARKERS + self.config.ADVANCED_FEATURES:
                processed_values[feature] = 0.0
                
        elif mode == 'advanced':
            # All features available
            for feature in self.model_features:
                processed_values[feature] = blood_values.get(feature, np.nan)
        
        else:
            raise ValueError(f"Unsupported analysis mode: {mode}")
        
        # Create DataFrame
        df = pd.DataFrame([processed_values])
        
        # Ensure all model features are present
        for feature in self.model_features:
            if feature not in df.columns:
                df[feature] = np.nan
        
        # Reorder columns to match model training
        df = df[self.model_features]
        
        # Handle missing values
        df = self._handle_missing_values(df, mode)
        
        return df
    
    def _handle_missing_values(self, df: pd.DataFrame, mode: str) -> pd.DataFrame:
        """Handle missing values in input data"""
        
        # Define default values for different parameter types
        default_values = {
            # Basic CBC defaults (approximate normal values)
            'white_blood_cells': 7.0,
            'red_blood_cells': 4.5,
            'hemoglobin': 13.5,
            'platelets': 250,
            
            # Tumor markers (normal values)
            'cea': 2.5,
            'ca125': 15.0,
            'afp': 5.0,
            'ca19_9': 20.0,
            'psa': 1.0,
            'ca15_3': 20.0,
            'ca27_29': 20.0,
            
            # Advanced features
            'ctcs': 0.0,
            'ctdna': 0.0,
            'rna_signature': 50.0
        }
        
        # Fill missing values
        for column in df.columns:
            if column in default_values:
                df[column] = df[column].fillna(default_values[column])
            else:
                # Use column mean as fallback
                if self.training_data is not None and column in self.training_data.columns:
                    mean_value = self.training_data[column].mean()
                    df[column] = df[column].fillna(mean_value)
                else:
                    df[column] = df[column].fillna(0.0)
        
        return df
    
    def _make_prediction(self, processed_data: pd.DataFrame) -> Dict[str, Any]:
        """Make cancer prediction using the loaded model"""
        
        # Get prediction and probabilities
        prediction = self.model.predict(processed_data)[0]
        probabilities = self.model.predict_proba(processed_data)[0]
        
        # Interpret results
        predicted_class = "Cancer" if prediction == 1 else "No Cancer"
        cancer_probability = float(probabilities[1])
        no_cancer_probability = float(probabilities[0])
        
        # Calculate confidence
        confidence = float(max(probabilities))
        
        results = {
            'predicted_class': predicted_class,
            'predicted_index': int(prediction),
            'cancer_probability': cancer_probability,
            'no_cancer_probability': no_cancer_probability,
            'confidence': confidence,
            'probabilities': {
                'No Cancer': no_cancer_probability,
                'Cancer': cancer_probability
            }
        }
        
        return results
    
    def _generate_feature_importance(self, processed_data: pd.DataFrame) -> Dict[str, Any]:
        """Generate feature importance analysis using SHAP"""
        
        feature_importance = {
            'shap_available': False,
            'feature_contributions': {},
            'top_features': [],
            'explanation_plot_path': None
        }
        
        try:
            if self.shap_explainer is not None:
                # Generate SHAP values
                shap_values = self.shap_explainer.shap_values(processed_data)
                
                # Handle different SHAP output formats
                if isinstance(shap_values, list):
                    # Binary classification - use positive class (index 1)
                    shap_values_cancer = shap_values[1][0] if len(shap_values) > 1 else shap_values[0][0]
                else:
                    shap_values_cancer = shap_values[0]
                
                # Create feature contributions dictionary
                feature_contributions = {}
                for i, feature in enumerate(self.model_features):
                    contribution = float(shap_values_cancer[i])
                    feature_contributions[feature] = {
                        'contribution': contribution,
                        'absolute_contribution': abs(contribution),
                        'value': float(processed_data.iloc[0][feature])
                    }
                
                # Sort features by absolute contribution
                sorted_features = sorted(
                    feature_contributions.items(),
                    key=lambda x: x[1]['absolute_contribution'],
                    reverse=True
                )
                
                # Get top 5 most important features
                top_features = [
                    {
                        'feature': feature,
                        'contribution': data['contribution'],
                        'value': data['value'],
                        'impact': 'increases' if data['contribution'] > 0 else 'decreases'
                    }
                    for feature, data in sorted_features[:5]
                ]
                
                feature_importance.update({
                    'shap_available': True,
                    'feature_contributions': feature_contributions,
                    'top_features': top_features
                })
                
                self.logger.info("✅ SHAP feature importance generated")
                
        except Exception as e:
            self.logger.warning(f"Failed to generate SHAP importance: {str(e)}")
        
        return feature_importance
    
    def _generate_medical_interpretation(self, 
                                       prediction_results: Dict, 
                                       feature_importance: Dict, 
                                       original_values: Dict,
                                       mode: str) -> Dict[str, Any]:
        """Generate medical interpretation of results"""
        
        cancer_prob = prediction_results['cancer_probability']
        confidence = prediction_results['confidence']
        
        # Determine risk level
        if cancer_prob >= self.config.HIGH_RISK_THRESHOLD:
            risk_level = 'High'
            risk_color = self.config.RISK_COLORS['High']
        elif cancer_prob >= self.config.MODERATE_RISK_THRESHOLD:
            risk_level = 'Moderate'
            risk_color = self.config.RISK_COLORS['Moderate']
        else:
            risk_level = 'Low'
            risk_color = self.config.RISK_COLORS['Low']
        
        # Generate specific recommendations
        recommendations = self._get_medical_recommendations(risk_level, cancer_prob, mode)
        
        # Analyze abnormal values
        abnormal_values = self._identify_abnormal_values(original_values)
        
        # Generate clinical notes
        clinical_notes = self._generate_clinical_notes(
            prediction_results, feature_importance, abnormal_values, mode
        )
        
        interpretation = {
            'risk_level': risk_level,
            'risk_color': risk_color,
            'risk_percentage': f"{cancer_prob * 100:.1f}%",
            'confidence_level': self._determine_confidence_level(prediction_results),
            'recommendations': recommendations,
            'abnormal_values': abnormal_values,
            'clinical_notes': clinical_notes,
            'analysis_limitations': self._get_analysis_limitations(mode)
        }
        
        return interpretation
    
    def _get_medical_recommendations(self, risk_level: str, cancer_prob: float, mode: str) -> Dict[str, Any]:
        """Get medical recommendations based on risk level"""
        
        base_recommendations = self.config.MEDICAL_RECOMMENDATIONS.get(
            risk_level.lower() + '_risk', 
            self.config.MEDICAL_RECOMMENDATIONS['low_risk']
        )
        
        recommendations = base_recommendations.copy()
        
        # Add mode-specific recommendations
        if mode == 'cbc':
            recommendations['additional_actions'].append(
                'Consider additional tumor marker testing for comprehensive assessment'
            )
        
        # Add probability-specific notes
        if cancer_prob > 0.9:
            recommendations['urgency'] = 'Urgent'
            recommendations['additional_actions'].insert(0, 
                'Immediate medical attention required - results suggest high likelihood of malignancy')
        elif cancer_prob > 0.7:
            recommendations['urgency'] = 'High Priority'
        elif cancer_prob > 0.5:
            recommendations['urgency'] = 'Standard Priority'
        else:
            recommendations['urgency'] = 'Routine'
        
        return recommendations
    
    def _identify_abnormal_values(self, blood_values: Dict[str, float]) -> List[Dict[str, Any]]:
        """Identify blood values that are outside normal ranges"""
        
        # Normal reference ranges
        reference_ranges = {
            'white_blood_cells': (4.0, 11.0, '10^9/L'),
            'red_blood_cells': (4.0, 5.5, '10^12/L'),
            'hemoglobin': (12.0, 16.0, 'g/dL'),
            'platelets': (150, 450, '10^9/L'),
            'cea': (0.0, 5.0, 'ng/mL'),
            'ca125': (0.0, 35.0, 'U/mL'),
            'afp': (0.0, 10.0, 'ng/mL'),
            'ca19_9': (0.0, 37.0, 'U/mL'),
            'psa': (0.0, 4.0, 'ng/mL'),
            'ca15_3': (0.0, 30.0, 'U/mL'),
            'ca27_29': (0.0, 38.0, 'U/mL')
        }
        
        abnormal_values = []
        
        for parameter, value in blood_values.items():
            if parameter in reference_ranges and value is not None:
                min_val, max_val, unit = reference_ranges[parameter]
                
                if value < min_val:
                    abnormal_values.append({
                        'parameter': parameter,
                        'value': value,
                        'reference_range': f"{min_val}-{max_val} {unit}",
                        'status': 'Low',
                        'severity': 'Moderate' if value < min_val * 0.5 else 'Mild'
                    })
                elif value > max_val:
                    abnormal_values.append({
                        'parameter': parameter,
                        'value': value,
                        'reference_range': f"{min_val}-{max_val} {unit}",
                        'status': 'High',
                        'severity': 'Severe' if value > max_val * 2 else 'Moderate' if value > max_val * 1.5 else 'Mild'
                    })
        
        return abnormal_values
    
    def _generate_clinical_notes(self, 
                               prediction_results: Dict, 
                               feature_importance: Dict, 
                               abnormal_values: List,
                               mode: str) -> List[str]:
        """Generate clinical notes for the analysis"""
        
        notes = []
        
        # Prediction summary
        cancer_prob = prediction_results['cancer_probability']
        notes.append(f"ML model predicts {cancer_prob*100:.1f}% probability of malignancy based on blood parameters.")
        
        # Feature importance insights
        if feature_importance['shap_available'] and feature_importance['top_features']:
            top_feature = feature_importance['top_features'][0]
            notes.append(
                f"Most influential parameter: {top_feature['feature']} "
                f"({top_feature['impact']} cancer probability)."
            )
        
        # Abnormal values summary
        if abnormal_values:
            severe_abnormal = [v for v in abnormal_values if v['severity'] == 'Severe']
            if severe_abnormal:
                notes.append(f"Severely abnormal values detected: {len(severe_abnormal)} parameters.")
            else:
                notes.append(f"{len(abnormal_values)} parameter(s) outside normal reference ranges.")
        
        # Mode-specific notes
        if mode == 'cbc':
            notes.append("Analysis based on basic CBC panel only. Additional tumor markers may provide more comprehensive assessment.")
        else:
            notes.append("Comprehensive analysis including tumor markers and advanced biomarkers.")
        
        # Confidence note
        confidence = prediction_results['confidence']
        if confidence > 0.9:
            notes.append("High confidence prediction - results are reliable.")
        elif confidence > 0.7:
            notes.append("Moderate confidence prediction - consider additional testing.")
        else:
            notes.append("Low confidence prediction - results should be interpreted cautiously.")
        
        return notes
    
    def _determine_confidence_level(self, prediction_results: Dict) -> str:
        """Determine confidence level based on prediction results"""
        
        confidence = prediction_results['confidence']
        
        if confidence >= self.config.CONFIDENCE_LEVELS['high']:
            return 'High'
        elif confidence >= self.config.CONFIDENCE_LEVELS['medium']:
            return 'Medium'
        else:
            return 'Low'
    
    def _get_analysis_limitations(self, mode: str) -> List[str]:
        """Get analysis limitations based on mode"""
        
        limitations = [
            "This is a screening tool only and should not replace professional medical diagnosis",
            "Results should be interpreted by qualified healthcare professionals",
            "Additional testing may be required for definitive diagnosis"
        ]
        
        if mode == 'cbc':
            limitations.extend([
                "Analysis limited to basic blood count parameters only",
                "Tumor markers not included in this analysis mode",
                "More comprehensive testing recommended for complete assessment"
            ])
        
        return limitations
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model"""
        
        info = {
            'model_loaded': self.model is not None,
            'model_path': self.config.BLOOD_MODEL_PATH,
            'shap_available': self.shap_explainer is not None,
            'supported_features': self.model_features,
            'analysis_modes': ['cbc', 'advanced']
        }
        
        if self.model is not None:
            info.update({
                'model_type': self.model.__class__.__name__,
                'feature_count': len(self.model_features)
            })
            
            if hasattr(self.model, 'n_estimators'):
                info['n_estimators'] = self.model.n_estimators
        
        return info

# Convenience function for external use
def analyze_blood_test(blood_values: Dict[str, float], mode: str = 'cbc') -> Dict[str, Any]:
    """
    Convenience function for blood test analysis
    
    Args:
        blood_values: Dictionary of blood parameter values
        mode: Analysis mode ('cbc' or 'advanced')
        
    Returns:
        Analysis results dictionary
    """
    analyzer = BloodTestAnalyzer()
    return analyzer.analyze(blood_values, mode)

# Example usage
if __name__ == "__main__":
    # Test the blood analyzer
    try:
        analyzer = BloodTestAnalyzer()
        model_info = analyzer.get_model_info()
        print("Model Info:", model_info)
        
        # Sample blood values for testing
        sample_values = {
            'white_blood_cells': 8.5,
            'red_blood_cells': 4.2,
            'hemoglobin': 12.8,
            'platelets': 220
        }
        
        results = analyzer.analyze(sample_values, mode='cbc')
        print(f"\nAnalysis Results:")
        print(f"Prediction: {results['prediction_results']['predicted_class']}")
        print(f"Cancer Probability: {results['prediction_results']['cancer_probability']:.3f}")
        print(f"Risk Level: {results['medical_interpretation']['risk_level']}")
        
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure your trained model file exists at the configured path.")