import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder

# =============================
# CONFIGURATION
# =============================
# UPDATED: Path to your dataset
DATA_PATH = r"D:\Multi modal cancer detection system\dataset\blood test\preprocessed_merged_cbc_dataset.csv"
MODEL_PATH = 'cancer_detection_model.joblib'

# =============================
# DATA LOADING AND ANALYSIS
# =============================
def load_and_analyze_data():
    """
    Loads the dataset and performs initial analysis.
    """
    print("=== LOADING AND ANALYZING DATA ===")
    try:
        df = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        print(f"ERROR: Dataset not found at {DATA_PATH}")
        return None, None
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    missing_values = df.isnull().sum()[df.isnull().sum() > 0]
    if not missing_values.empty:
        print(f"Missing values:\n{missing_values}")
    
    # Identify target column
    if 'is_cancer_encoded' in df.columns:
        target_col = 'is_cancer_encoded'
    elif 'is_cancer' in df.columns:
        target_col = 'is_cancer'
    else:
        print("ERROR: No target column found!")
        return None, None
    
    print(f"Target column: {target_col}")
    
    # Get and print target distribution
    target_counts = df[target_col].value_counts()
    print(f"Target distribution:\n{target_counts}")
    
    # FIX: Correctly format the percentage distribution by iterating over the Series
    target_percentages = df[target_col].value_counts(normalize=True) * 100
    print("Target distribution (%):")
    for index, value in target_percentages.items():
        print(f"  {index}: {value:.2f}%")
    
    return df, target_col

# =============================
# DATA PREPROCESSING
# =============================
def preprocess_data(df, target_col):
    """
    Prepares the data for training.
    """
    print("=== PREPROCESSING DATA ===")
    
    # Drop non-numeric and unnecessary columns
    if 'is_cancer' in df.columns:
        df = df.drop(columns=['is_cancer', 'cancer_type', 'source'], errors='ignore')

    # Convert object columns to numeric where possible
    for col in df.columns:
        if df[col].dtype == 'object' and col != target_col:
            try:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            except ValueError:
                # If conversion fails, apply Label Encoding or one-hot encoding
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])

    # Fill missing values with the mean of the column
    df = df.fillna(df.mean(numeric_only=True))
    
    # Separate features and target
    features = df.drop(columns=[target_col], errors='ignore')
    target = df[target_col]
    
    print(f"Features shape: {features.shape}")
    print(f"Target shape: {target.shape}")
    
    return features, target

# =============================
# MODEL TRAINING AND EVALUATION
# =============================
def train_model(X, y):
    """
    Trains a RandomForest model and evaluates its performance.
    """
    print("=== TRAINING MODEL ===")
    
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Initialize and train the model
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)
    
    # Make predictions and evaluate
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    print("\n--- Model Evaluation ---")
    print(f"Training accuracy: {model.score(X_train, y_train):.4f}")
    print(f"Testing accuracy: {model.score(X_test, y_test):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    auc_score = roc_auc_score(y_test, y_pred_proba)
    print(f"AUC Score: {auc_score:.4f}")
    
    return model

# =============================
# MODEL SAVING AND LOADING
# =============================
def save_model(model):
    """
    Saves the trained model to a file.
    """
    print("=== SAVING MODEL ===")
    joblib.dump(model, MODEL_PATH)
    print(f"✅ Model saved to {MODEL_PATH}")

def load_model():
    """
    Loads a model from a file.
    """
    print("Loading model...")
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model file not found at {MODEL_PATH}")
        return None
    model = joblib.load(MODEL_PATH)
    print("✅ Model loaded successfully")
    return model

# =============================
# MAIN EXECUTION
# =============================
def main():
    """
    Main function to run the entire training pipeline.
    """
    df, target_col = load_and_analyze_data()
    if df is None or target_col is None:
        return
        
    X, y = preprocess_data(df, target_col)
    
    model = train_model(X, y)
    
    save_model(model)

if __name__ == "__main__":
    main()
    from sklearn.metrics import confusion_matrix

def train_model(X, y):
    """
    Trains a RandomForest model and evaluates its performance.
    """
    print("=== TRAINING MODEL ===")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train
    model = RandomForestClassifier(
        n_estimators=100, random_state=42, class_weight='balanced'
    )
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # --- Evaluation ---
    print("\n--- Model Evaluation ---")
    print(f"Training accuracy: {model.score(X_train, y_train):.4f}")
    print(f"Testing accuracy: {model.score(X_test, y_test):.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    auc_score = roc_auc_score(y_test, y_pred_proba)
    print(f"AUC Score: {auc_score:.4f}")
    
    # --- Confusion Matrix ---
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual {cls}" for cls in model.classes_],
        columns=[f"Predicted {cls}" for cls in model.classes_]
    )
    print("\nConfusion Matrix:")
    print(cm_df)
    
    # --- Optional: Heatmap ---
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=model.classes_,
                yticklabels=model.classes_)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.show()
    
    return model
