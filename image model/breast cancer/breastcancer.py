# breastcancer.py (Corrected & Improved)

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
                             classification_report, roc_auc_score)
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import numpy as np
import os # <-- ENHANCEMENT: Added for path handling

# ==============================
# 1. Configurations
# ==============================
data_dir = r"D:\Multi modal cancer detection system\dataset\breast cancer\BreaKHis_v1\BreaKHis_v1\histology_slides\breast"
batch_size = 32
num_epochs = 50
learning_rate = 0.001
patience = 7 # <-- ENHANCEMENT: Increased patience for fine-tuning
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ==============================
# 2. Preprocessing
# ==============================
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(), # <-- ENHANCEMENT: Added vertical flip
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2), # <-- ENHANCEMENT: Added color jitter
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ==============================
# 3. Dataset + Split (Stratified)
# ==============================
base_dataset = datasets.ImageFolder(data_dir)

# Stratified split
targets = [y for _, y in base_dataset.samples]
train_idx, test_idx = train_test_split(
    np.arange(len(targets)), test_size=0.2, stratify=targets, random_state=42
)
train_idx, val_idx = train_test_split(
    train_idx, test_size=0.2, stratify=np.array(targets)[train_idx], random_state=42
)

# A custom wrapper to apply transforms to subsets
class TransformedSubset(torch.utils.data.Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform
    def __getitem__(self, index):
        x, y = self.subset[index]
        if self.transform:
            x = self.transform(x)
        return x, y
    def __len__(self):
        return len(self.subset)

train_subset = torch.utils.data.Subset(base_dataset, train_idx)
val_subset = torch.utils.data.Subset(base_dataset, val_idx)
test_subset = torch.utils.data.Subset(base_dataset, test_idx)

train_dataset = TransformedSubset(train_subset, transform=train_transform)
val_dataset = TransformedSubset(val_subset, transform=test_transform)
test_dataset = TransformedSubset(test_subset, transform=test_transform)


# Class balancing for the training set
class_counts = np.bincount([targets[i] for i in train_idx])
class_weights = 1. / class_counts
sample_weights = np.array([class_weights[targets[i]] for i in train_idx])
sampler = WeightedRandomSampler(torch.from_numpy(sample_weights).double(), num_samples=len(sample_weights), replacement=True)

train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

print("Classes:", base_dataset.classes)
print("Class counts in training set:", class_counts)
print("Train/Val/Test sizes:", len(train_dataset), len(val_dataset), len(test_dataset))

# ==============================
# 4. Model (Fine-Tuning)
# ==============================
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

# Freeze all layers first
for param in model.parameters():
    param.requires_grad = False

# Unfreeze the last convolutional block (layer4) for fine-tuning
for param in model.layer4.parameters():
    param.requires_grad = True

# Replace the final layer for our 3 classes
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 3)
model = model.to(device)

criterion = nn.CrossEntropyLoss()

# <-- CRITICAL FIX: Use differential learning rates
# We pass a list of parameter groups to the optimizer, each with its own 'lr'.
print("Setting up optimizer with differential learning rates...")
print(f"  - New classifier head (model.fc) LR: {learning_rate}")
print(f"  - Fine-tuned block (model.layer4) LR: {learning_rate * 0.01}")

optimizer = optim.Adam([
    {'params': model.fc.parameters(), 'lr': learning_rate},
    {'params': model.layer4.parameters(), 'lr': learning_rate * 0.01} # 100x smaller LR
])

scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.1, verbose=True)

# ==============================
# 5. Training with Early Stopping
# ==============================
def train_model():
    best_val_loss = np.inf
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        # Validation
        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_train_loss = running_loss / len(train_dataset)
        avg_val_loss = val_loss / len(val_dataset)
        acc = 100 * correct / total

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_acc"].append(acc)

        print(f"Epoch [{epoch+1}/{num_epochs}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {acc:.2f}%")

        scheduler.step(avg_val_loss)

        # Early stopping
        if avg_val_loss < best_val_loss:
            print(f"Validation loss decreased ({best_val_loss:.4f} --> {avg_val_loss:.4f}). Saving model...")
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), "best_breast_cancer_model.pth")
        else:
            patience_counter += 1
            print(f"Early stopping counter: {patience_counter}/{patience}")
            if patience_counter >= patience:
                print("Early stopping triggered.")
                break
    return history

history = train_model()

# ==============================
# 6. Evaluation
# ==============================
print("\n--- Final Evaluation on Test Set ---")
model.load_state_dict(torch.load("best_breast_cancer_model.pth"))
model.eval()
all_preds, all_labels, all_probs = [], [], []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()
        _, predicted = torch.max(outputs, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs)

# Classification report
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=base_dataset.classes, digits=4))

# ROC-AUC (Multi-class One-vs-Rest)
all_labels_bin = label_binarize(all_labels, classes=[0, 1, 2])
all_probs = np.array(all_probs)
roc_auc = roc_auc_score(all_labels_bin, all_probs, average="macro", multi_class="ovr")
print(f"\nMacro AUC-ROC Score: {roc_auc:.4f}")

# Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
disp = ConfusionMatrixDisplay(cm, display_labels=base_dataset.classes)
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.show()

print("\nBest model saved as best_breast_cancer_model.pth")