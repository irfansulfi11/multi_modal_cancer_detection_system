import joblib
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==============================
# 1. Load Models
# ==============================
blood_model = joblib.load(r"D:\Multi modal cancer detection system\blood model\cancer_detection_model.joblib")

# Rebuild ResNet50 for image model
breast_model = models.resnet50(weights=None)  # updated for new torchvision
num_ftrs = breast_model.fc.in_features
breast_model.fc = nn.Linear(num_ftrs, 3)  # Normal, Benign, Malignant
breast_model.load_state_dict(torch.load(
    r"D:\Multi modal cancer detection system\image model\best_breast_cancer_model.pth",
    map_location="cpu"
))
breast_model.eval()

# ==============================
# 2. Image Preprocessing
# ==============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def preprocess_image(image_path):
    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0)

# ==============================
# 3. Blood Input Preparation
# ==============================
def prepare_blood_input(blood_features, mode="cbc"):
    all_features = [
        'white_blood_cells', 'red_blood_cells', 'hemoglobin', 'platelets',
        'cea', 'ca125', 'afp', 'ca19_9', 'psa', 'ca15_3', 'ca27_29',
        'ctcs', 'ctdna', 'rna_signature'
    ]
    
    if mode == "cbc":
        print("\n⚠️ CBC mode selected. Biomarker features (CEA, CA125, AFP, etc.) not available → defaulting them to 0.")
        full_sample = blood_features + [0] * (len(all_features) - 4)
    else:
        full_sample = blood_features
    
    return pd.DataFrame([full_sample], columns=all_features)

# ==============================
# 4. Prediction Function
# ==============================
def predict_multimodal(blood_features, image_path, mode="cbc"):
    # Blood model prediction
    blood_df = prepare_blood_input(blood_features, mode=mode)
    blood_prob = blood_model.predict_proba(blood_df)[0]
    blood_pred = np.argmax(blood_prob)

    # Image model prediction
    image_tensor = preprocess_image(image_path)
    with torch.no_grad():
        image_logits = breast_model(image_tensor)
        image_prob_3 = torch.softmax(image_logits, dim=1).numpy()[0]

    # Map 3 → 2 classes
    p_non_cancer = image_prob_3[0]  # Normal
    p_cancer = image_prob_3[1] + image_prob_3[2]  # Benign + Malignant
    image_prob_2 = np.array([p_non_cancer, p_cancer])
    image_prob_2 = image_prob_2 / image_prob_2.sum()
    image_pred = np.argmax(image_prob_2)

    # Weighted fusion (70% image, 30% blood)
    final_prob = 0.7 * image_prob_2 + 0.3 * blood_prob
    final_pred = np.argmax(final_prob)

    return blood_pred, blood_prob, image_pred, image_prob_2, final_pred, final_prob

# ==============================
# 5. Visualization
# ==============================
def plot_probabilities(blood_prob, image_prob, final_prob):
    labels = ["Non-Cancer", "Cancer"]
    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x - width, blood_prob, width, label="Blood Model")
    ax.bar(x, image_prob, width, label="Image Model")
    ax.bar(x + width, final_prob, width, label="Fusion (70% Image, 30% Blood)")

    ax.set_ylabel("Probability")
    ax.set_title("Cancer Prediction Probabilities")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    plt.ylim(0, 1)
    plt.show()

# ==============================
# 6. Example Usage
# ==============================
if __name__ == "__main__":
    mode = input("Choose mode (cbc / advanced): ").strip().lower()

    if mode == "cbc":
        blood_sample = [6000, 4.7, 13.5, 250000]  # Example CBC values
    else:
        blood_sample = [6000, 4.7, 13.5, 250000, 2.1, 35.0, 4.5, 12.3, 0.8, 26.1, 17.5, 50, 120, 0.9]

    image_path = r"D:\Multi modal cancer detection system\fusion\test\mali_200.png"

    blood_pred, blood_prob, image_pred, image_prob, final_pred, final_prob = predict_multimodal(
        blood_sample, image_path, mode=mode
    )

    classes = ["Non-Cancer", "Cancer"]

    print("\n--- Model-wise Results ---")
    print("Blood Model Prediction:", classes[blood_pred], "| Probabilities:", blood_prob)
    print("Image Model Prediction:", classes[image_pred], "| Probabilities:", image_prob)

    print("\n--- Final Fusion Result (70% Image, 30% Blood) ---")
    print("Final Prediction:", classes[final_pred])
    print("Class Probabilities:", final_prob)

    # Visualization
    plot_probabilities(blood_prob, image_prob, final_prob)
