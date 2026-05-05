"""
Multi-modal Fusion Model for Cancer Detection
Combines blood test analysis and histopathology image analysis
Based on your existing trained models and fusion logic
"""

import numpy as np
import logging
from typing import Dict, Any, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime
import json
from config import Config

# --------------------------------------------------
# LOGGING
# --------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --------------------------------------------------
# DATA CLASS
# --------------------------------------------------
@dataclass
class FusionResult:
    final_prediction: Optional[str]
    final_probability: Optional[float]
    confidence_score: Optional[float]
    blood_prediction: Optional[str]
    blood_probability: Optional[float]
    image_prediction: Optional[str]
    image_probability: Optional[float]
    fusion_method: str
    risk_category: Optional[str]
    class_probabilities: Optional[Dict[str, float]]
    explanation: Dict[str, Any]
    recommendations: Dict[str, Any]

# --------------------------------------------------
# MAIN CLASS
# --------------------------------------------------
class MultiModalFusion:

    def __init__(self, config: Optional[Dict[str, Any]] = None):

        self.config = Config()
        self.logger = logging.getLogger(__name__)

        self.fusion_config = config or {}
        self.fusion_method = self.fusion_config.get("fusion_method", "weighted_average")

        self.image_weight = self.fusion_config.get("image_weight", 0.7)
        self.blood_weight = self.fusion_config.get("blood_weight", 0.3)

        total = self.image_weight + self.blood_weight
        if total != 1:
            self.image_weight /= total
            self.blood_weight /= total

        self.high_risk_threshold = 0.8
        self.moderate_risk_threshold = 0.5
        self.low_risk_threshold = 0.2

        self.fusion_methods = {
            "weighted_average": self._weighted_average_fusion
        }

        self.logger.info("Fusion model initialized")

    # --------------------------------------------------
    # CORE FUSION
    # --------------------------------------------------
    def fuse_predictions(
        self,
        blood_results: Optional[Dict[str, Any]] = None,
        image_results: Optional[Dict[str, Any]] = None,
        blood_values=None,
        image_path=None
    ) -> Dict[str, Any]:

        blood_pred, blood_prob = self._extract_blood_prediction(blood_results)
        image_pred, image_prob = self._extract_image_prediction(image_results)

        fused_prob = self._weighted_average_fusion(blood_prob, image_prob)

        # ---------- HANDLE NO DATA ----------
        if fused_prob is None:
            return {
                "final_prediction": None,
                "final_probability": None,
                "confidence_score": None,
                "blood_prediction": blood_pred,
                "blood_probability": blood_prob,
                "image_prediction": image_pred,
                "image_probability": image_prob,
                "fusion_method": self.fusion_method,
                "risk_category": None,
                "class_probabilities": None,
                "fusion_timestamp": datetime.now().isoformat()
            }

        # ---------- FINAL PRED ----------
        final_prediction = "Cancer" if fused_prob >= 0.5 else "No Cancer"
        confidence_score = abs(fused_prob - 0.5) * 2
        risk_category = self._determine_risk_category(fused_prob, confidence_score)

        fusion_result = FusionResult(
            final_prediction=final_prediction,
            final_probability=float(fused_prob),
            confidence_score=float(confidence_score),
            blood_prediction=blood_pred,
            blood_probability=blood_prob,
            image_prediction=image_pred,
            image_probability=image_prob,
            fusion_method=self.fusion_method,
            risk_category=risk_category,
            class_probabilities={
                "No Cancer": float(1 - fused_prob),
                "Cancer": float(fused_prob)
            },
            explanation={},
            recommendations={}
        )

        return {
            "final_prediction": fusion_result.final_prediction,
            "final_probability": fusion_result.final_probability,
            "confidence_score": fusion_result.confidence_score,
            "blood_prediction": fusion_result.blood_prediction,
            "blood_probability": fusion_result.blood_probability,
            "image_prediction": fusion_result.image_prediction,
            "image_probability": fusion_result.image_probability,
            "fusion_method": fusion_result.fusion_method,
            "risk_category": fusion_result.risk_category,
            "class_probabilities": fusion_result.class_probabilities,
            "fusion_timestamp": datetime.now().isoformat()
        }

    # --------------------------------------------------
    # FUSION LOGIC
    # --------------------------------------------------
    def _weighted_average_fusion(self, blood_prob, image_prob):

        if blood_prob is None and image_prob is None:
            return None

        if blood_prob is None:
            return float(image_prob)

        if image_prob is None:
            return float(blood_prob)

        return float(
            self.image_weight * image_prob +
            self.blood_weight * blood_prob
        )

    # --------------------------------------------------
    # EXTRACT BLOOD
    # --------------------------------------------------
    def _extract_blood_prediction(self, blood_results):

        if blood_results is None:
            return None, None

        try:
            pred = blood_results.get("prediction_results", {})
            prob = pred.get("cancer_probability")
            label = pred.get("predicted_class")
            return label, float(prob) if prob is not None else None
        except:
            return None, None

    # --------------------------------------------------
    # EXTRACT IMAGE
    # --------------------------------------------------
    def _extract_image_prediction(self, image_results):

        if image_results is None:
            return None, None

        try:
            pred = image_results.get("prediction_results", {})

            prob = pred.get("cancer_probability")

            if prob is None:
                probs3 = pred.get("class_probabilities", {})
                prob = probs3.get("Malignant", 0)

            label = pred.get("predicted_class_2class")
            if label is None:
                label = "Cancer" if prob >= 0.5 else "No Cancer"

            return label, float(prob)
        except:
            return None, None

    # --------------------------------------------------
    # RISK CATEGORY
    # --------------------------------------------------
    def _determine_risk_category(self, p, c):

        if p >= self.high_risk_threshold:
            return "High Risk"
        elif p >= self.moderate_risk_threshold:
            return "Moderate Risk"
        elif p >= self.low_risk_threshold:
            return "Low Risk"
        else:
            return "Very Low Risk"


# --------------------------------------------------
# QUICK TEST
# --------------------------------------------------
if __name__ == "__main__":

    fusion = MultiModalFusion()

    blood = {"prediction_results": {"predicted_class": "Cancer", "cancer_probability": 0.7}}
    image = {"prediction_results": {"predicted_class": "Malignant",
                                    "class_probabilities": {"Normal":0.1,"Benign":0.2,"Malignant":0.7}}}

    print(json.dumps(fusion.fuse_predictions(blood, image), indent=2))
