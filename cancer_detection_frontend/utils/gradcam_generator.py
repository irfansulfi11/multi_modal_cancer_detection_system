import os
import logging
from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from datetime import datetime
import json

from config import Config

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM) implementation
    """
    def __init__(self, model: nn.Module, target_layer: nn.Module = None):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.config = Config()
        self.logger = logging.getLogger(__name__)
        
        self.model.eval()
        
        if self.target_layer is None:
            self.target_layer = self._find_target_layer()
        
        self._register_hooks()
    
    def _find_target_layer(self) -> nn.Module:
        if hasattr(self.model, 'layer4'):
            return self.model.layer4[-1]
        
        conv_layers = [m for m in self.model.modules() if isinstance(m, nn.Conv2d)]
        if conv_layers:
            return conv_layers[-1]
        else:
            raise ValueError("No convolutional layers found in the model")
    
    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)
    
    def generate_cam(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None, 
                     retain_graph: bool = False) -> Tuple[np.ndarray, torch.Tensor]:
        device = next(self.model.parameters()).device
        input_tensor = input_tensor.to(device)
        
        self.model.zero_grad()
        output = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        
        target = output[:, class_idx]
        target.backward(retain_graph=retain_graph)
        
        if self.gradients is None or self.activations is None:
            raise RuntimeError("Gradients or activations not captured.")
        
        weights = torch.mean(self.gradients, dim=[2, 3], keepdim=True)
        cam = torch.relu(torch.sum(weights * self.activations, dim=1, keepdim=True))
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam, output

class GradCAMVisualizer:
    """
    High-level class for generating and saving Grad-CAM visualizations
    """
    def __init__(self):
        self.config = Config()
        self.logger = logging.getLogger(__name__)
    
    def create_visualization(self, 
                           original_image: Union[str, Image.Image, np.ndarray],
                           cam: np.ndarray,
                           prediction_results: Dict[str, Any],
                           save_path: Optional[str] = None):
        if isinstance(original_image, str):
            img = Image.open(original_image).convert('RGB')
        elif isinstance(original_image, Image.Image):
            img = original_image.convert('RGB')
        else:
            img = Image.fromarray(original_image)
        
        img_resized = img.resize((cam.shape[1], cam.shape[0]), Image.Resampling.LANCZOS)
        img_array = np.array(img_resized) / 255.0
        
        heatmap = self._create_heatmap(cam)
        overlay = self._create_overlay(img_array, heatmap)
        
        fig = self._create_comprehensive_plot(img_array, cam, heatmap, overlay, prediction_results)
        
        if save_path:
            plt.savefig(save_path, dpi=self.config.PLOT_DPI, bbox_inches='tight')
            plt.close(fig) # IMPORTANT: Close the figure to free up memory
        
        return {'save_path': save_path}
    
    def _create_heatmap(self, cam: np.ndarray) -> np.ndarray:
        colormap = cm.get_cmap(self.config.GRADCAM_COLORMAP)
        heatmap = colormap(cam)[:, :, :3]
        return heatmap
    
    def _create_overlay(self, image: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
        overlay = image * (1 - self.config.GRADCAM_ALPHA) + heatmap * self.config.GRADCAM_ALPHA
        return np.clip(overlay, 0, 1)
    
    def _create_comprehensive_plot(self, image, cam, heatmap, overlay, prediction_results):
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        fig.suptitle('Grad-CAM Analysis', fontsize=16, fontweight='bold')

        axes[0].imshow(image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')

        axes[1].imshow(heatmap)
        axes[1].set_title('Heatmap')
        axes[1].axis('off')

        axes[2].imshow(overlay)
        axes[2].set_title('Overlay')
        axes[2].axis('off')

        self._plot_prediction_results(axes[3], prediction_results)

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        return fig
    
    def _plot_prediction_results(self, ax, prediction_results):
        probs = prediction_results.get('probabilities', {})
        classes = list(probs.keys())
        values = list(probs.values())
        
        ax.barh(classes, values, color='skyblue')
        ax.set_title('Prediction Probabilities')
        ax.set_xlabel('Probability')
        ax.set_xlim(0, 1)
        for index, value in enumerate(values):
            ax.text(value, index, f' {value:.2f}')

# --- This function has been replaced with your new code ---
def generate_gradcam_visualization(image_path: str, 
                                 model: nn.Module, 
                                 session_id: str,
                                 class_idx: Optional[int] = None,
                                 save_dir: Optional[str] = None) -> str:
    logger = logging.getLogger(__name__)
    config = Config()
    
    try:
        image = Image.open(image_path).convert('RGB')
        transform = transforms.Compose([
            transforms.Resize(config.IMAGE_INPUT_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        input_tensor = transform(image).unsqueeze(0)
        
        gradcam = GradCAM(model)
        cam, output = gradcam.generate_cam(input_tensor, class_idx)
        
        probabilities = torch.softmax(output, dim=1).detach().cpu().numpy()[0]
        predicted_class_idx = np.argmax(probabilities)
        
        prediction_results = {
            'predicted_class': config.CLASS_NAMES[predicted_class_idx],
            'probabilities': {config.CLASS_NAMES[i]: float(p) for i, p in enumerate(probabilities)}
        }
        
        visualizer = GradCAMVisualizer()
        
        # ✅ Always save inside static/uploads/processed
        static_dir = os.path.join('static', 'uploads', 'processed')
        os.makedirs(static_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'gradcam_{session_id}_{timestamp}.png'
        save_path = os.path.join(static_dir, filename)
        
        visualizer.create_visualization(image_path, cam, prediction_results, save_path)
        
        logger.info(f"Grad-CAM visualization saved to: {save_path}")
        
        # ✅ Return relative path inside static
        return f'/static/uploads/processed/{filename}'
        
    except Exception as e:
        logger.error(f"Error generating Grad-CAM visualization: {str(e)}")
        raise