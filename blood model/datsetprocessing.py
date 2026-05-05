import pandas as pd
import os

# File paths
input_path = r"D:\Multi modal cancer detection system\dataset\blood test\merged_cbc_dataset.csv"
output_path = r"D:\Multi modal cancer detection system\dataset\blood test\preprocessed_merged_cbc_dataset.csv"

# Load dataset
df = pd.read_csv(input_path)

# ---------------------------
# Step 1: Handle missing values
# ---------------------------
# Count missing values before imputation
missing_before = df.isnull().sum().sum()

# Impute numerical columns with median
for col in df.select_dtypes(include=['float64', 'int64']).columns:
    median_val = df[col].median()
    df[col] = df[col].fillna(median_val)

# ---------------------------
# Step 2: Standardize labels
# ---------------------------
df['is_cancer'] = df['is_cancer'].astype(str).str.strip().str.lower()

df['is_cancer'] = df['is_cancer'].replace({
    '0': 'healthy',
    'healthy': 'healthy',
    '1': 'cancer',
    'cancer': 'cancer'
})

# ---------------------------
# Step 3: Encode labels
# ---------------------------
label_map = {'healthy': 0, 'cancer': 1}
df['is_cancer_encoded'] = df['is_cancer'].map(label_map)

# ---------------------------
# Step 4: Save cleaned dataset
# ---------------------------
df.to_csv(output_path, index=False)

# ---------------------------
# Step 5: Output summary
# ---------------------------
missing_after = df.isnull().sum().sum()
label_distribution = df['is_cancer_encoded'].value_counts().to_dict()

print("✅ Preprocessing complete")
print(f"📉 Missing values imputed: {missing_before}")
print(f"📂 Final dataset saved at: {output_path}")
print("📊 Label distribution (after encoding):", label_distribution)
