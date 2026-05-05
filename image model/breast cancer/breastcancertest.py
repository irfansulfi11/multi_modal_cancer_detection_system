# breastcancertest.py (Corrected)

import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import cv2
import os

# ==============================
# 1. Configurations
# ==============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class_names = ['benign', 'malignant', 'normal'] # <-- FIX: Make sure this order matches the training folder order! Check the output of `print(base_dataset.classes)` from the training script.

# Path to your single test image
image_path = r"D:\Multi modal cancer detection system\dataset\breast cancer\BreaKHis_v1\BreaKHis_v1\histology_slides\breast\malignant\SOB\mucinous_carcinoma\SOB_M_MC_14-16456\200X\SOB_M_MC-14-16456-200-017.png"
# Path to your trained model
model_path = "best_breast_cancer_model.pth" # <-- FIX: Simplified path. Assumes model is in the same folder.

# ==============================
# 2. Preprocessing (same as validation/test)
# ==============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load image
try:
    pil_img = Image.open(image_path).convert("RGB")
except FileNotFoundError:
    print(f"Error: Image not found at {image_path}")
    exit()

input_tensor = transform(pil_img).unsqueeze(0).to(device)

# ==============================
# 3. Load Model
# ==============================
# <-- CRITICAL FIX: Initialize the model with the SAME pre-trained architecture as in training.
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
num_ftrs = model.fc.in_features
# Recreate the final layer to match the saved model's structure
model.fc = nn.Linear(num_ftrs, len(class_names))
model = model.to(device)

# Load your fine-tuned weights
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file not found at: {model_path}. Make sure you have run the training script first.")

print("Loading model from:", model_path)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# ==============================
# 4. Grad-CAM Implementation
# ==============================
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_layers()

    def hook_layers(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook) # <-- FIX: Use register_backward_hook for newer PyTorch versions.

    def generate(self, input_tensor, class_idx=None):
        self.model.zero_grad()
        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        loss = output[:, class_idx]
        loss.backward()

        # Check if gradients are available
        if self.gradients is None:
            raise RuntimeError("Gradients are not available. Hook might have failed.")

        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        for i in range(self.activations.shape[1]):
            self.activations[:, i, :, :] *= pooled_gradients[i]
            
        heatmap = torch.mean(self.activations, dim=1).squeeze()
        heatmap = torch.relu(heatmap)
        heatmap /= torch.max(heatmap) + 1e-8 # Normalize
        
        return heatmap.cpu().numpy(), output

# Initialize Grad-CAM (last conv layer of the last block of ResNet)
grad_cam = GradCAM(model, model.layer4[-1].conv3)

# ==============================
# 5. Run Inference + Grad-CAM
# ==============================
cam, output = grad_cam.generate(input_tensor)

# Prediction
probs = torch.softmax(output, dim=1).detach().cpu().numpy()[0]
pred_idx = np.argmax(probs)
pred_class = class_names[pred_idx]
confidence = probs[pred_idx]

print("\n--- Prediction ---")
print(f"Predicted Class: {pred_class} (Confidence: {confidence:.2%})")
print("Probabilities:")
for i, class_name in enumerate(class_names):
    print(f"  - {class_name}: {probs[i]:.2%}")

# ==============================
# 6. Visualization
# ==============================
# Original image (unnormalized for display)
img = np.array(pil_img.resize((224, 224))) / 255.0

# Heatmap
heatmap = cv2.resize(cam, (img.shape[1], img.shape[0]))
heatmap = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
overlay = heatmap * 0.5 + np.uint8(img * 255) * 0.5
overlay = overlay / np.max(overlay) # Normalize to prevent clipping

# Show
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
plt.imshow(img)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(heatmap)
plt.title("Grad-CAM Heatmap")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(overlay)
plt.title(f"Overlay (Prediction: {pred_class})")
plt.axis("off")

plt.tight_layout()
plt.show()