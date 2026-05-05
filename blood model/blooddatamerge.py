import pandas as pd
import os

# File paths
synthetic_path = r"D:\Multi modal cancer detection system\dataset\blood test\synthetic_cbc_dataset_with_types.csv"
real_path = r"D:\Multi modal cancer detection system\dataset\blood test\diagnoses_with_cancer_label.csv"
save_dir = r"D:\Multi modal cancer detection system\dataset\blood test"
save_path = os.path.join(save_dir, "merged_cbc_dataset.csv")

# Load datasets
synthetic = pd.read_csv(synthetic_path)
real = pd.read_csv(real_path)

# Normalize column names
synthetic.columns = synthetic.columns.str.strip().str.lower().str.replace(" ", "_")
real.columns = real.columns.str.strip().str.lower().str.replace(" ", "_")

# Map equivalent features
feature_map = {
    "wbc": "white_blood_cells",
    "rbc": "red_blood_cells",
    "hemoglobin": "hemoglobin",
    "platelets": "platelets",  # may not exist in real dataset
    "label": "is_cancer"
}

# Rename synthetic columns to match real dataset
synthetic_renamed = synthetic.rename(columns=feature_map)

# Ensure both have 'is_cancer' as the label column
if "is_cancer" not in synthetic_renamed.columns and "label" in synthetic_renamed.columns:
    synthetic_renamed["is_cancer"] = synthetic_renamed["label"]

if "is_cancer" not in real.columns:
    raise ValueError("Real dataset does not have 'is_cancer' label!")

# Select common mapped features + keep biomarkers from synthetic
common_features = ["white_blood_cells", "red_blood_cells", "hemoglobin", "platelets", "is_cancer"]

synthetic_final = synthetic_renamed[common_features + [c for c in synthetic_renamed.columns if c not in common_features]]
real_final = real[[c for c in common_features if c in real.columns]].copy()

# Add source column
synthetic_final["source"] = "synthetic"
real_final["source"] = "real"

# Combine
merged = pd.concat([synthetic_final, real_final], ignore_index=True)

# Save merged dataset
merged.to_csv(save_path, index=False)

print("✅ Merged dataset created with shape:", merged.shape)
print(f"📂 Saved at: {save_path}")
