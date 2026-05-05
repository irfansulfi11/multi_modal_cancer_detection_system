import pandas as pd
import numpy as np
import joblib
import os
import shap

# =================================================================
# CONFIGURATION
# =================================================================
MODEL_PATH = 'cancer_detection_model.joblib'
# ADDED: Path to the original training dataset for SHAP analysis
DATA_PATH = r"D:\Multi modal cancer detection system\dataset\blood test\preprocessed_merged_cbc_dataset.csv"

# Define the full list of features the model was trained on
MODEL_FEATURES = [
    'white_blood_cells', 'red_blood_cells', 'hemoglobin', 'platelets',
    'cea', 'ca125', 'afp', 'ca19_9', 'psa', 'ca15_3',
    'ca27_29', 'ctcs', 'ctdna', 'rna_signature',
    'is_cancer_encoded' # The target feature, will be dropped during prediction
]

# Create a mapping from user-friendly names to model feature names
FEATURE_MAP = {
    'white_blood_cells': 'white_blood_cells',
    'red_blood_cells': 'red_blood_cells',
    'hemoglobin': 'hemoglobin',
    'platelets': 'platelets',
    'cea': 'cea',
    'ca125': 'ca125',
    'afp': 'afp',
    'ca19_9': 'ca19_9',
    'psa': 'psa',
    'ca15_3': 'ca15_3',
    'ca27_29': 'ca27_29',
    'ctcs': 'ctcs',
    'ctdna': 'ctdna',
    'rna_signature': 'rna_signature'
}

# Add a list of features to be prompted from the user
PROMPT_FEATURES = [
    ('white_blood_cells', "White Blood Cells (10^9/L)"),
    ('red_blood_cells', "Red Blood Cells (10^12/L)"),
    ('hemoglobin', "Hemoglobin (g/dL)"),
    ('platelets', "Platelets (10^9/L)"),
    ('cea', "CEA (ng/mL)"),
    ('ca125', "CA125 (U/mL)"),
    ('afp', "AFP (ng/mL)"),
    ('ca19_9', "CA19-9 (U/mL)"),
    ('psa', "PSA (ng/mL)"),
    ('ca15_3', "CA15-3 (U/mL)"),
    ('ca27_29', "CA27-29 (U/mL)"),
    ('ctcs', "CTCs (cells/7.5mL)"),
    ('ctdna', "ctDNA (% mutant allele)"),
    ('rna_signature', "RNA Signature (score)")
]

# =================================================================
# HELPER FUNCTIONS
# =================================================================
def load_model_and_features():
    """Loads the trained model and extracts expected features."""
    print("Loading improved model...")
    try:
        model = joblib.load(MODEL_PATH)
        print("✅ Loaded RandomForest model")
        
        # Get the feature names from the model's training data
        model_feature_names = list(FEATURE_MAP.values())
        print(f"Features expected by model: {len(model_feature_names)}")
        return model, model_feature_names
    except FileNotFoundError:
        print("❌ Model file not found. Please run bloodtraining.py first.")
        return None, None
    except Exception as e:
        print(f"❌ An error occurred while loading the model: {e}")
        return None, None

def get_patient_data():
    """Prompts the user for patient data or uses sample values."""
    print("\n" + "=" * 50)
    print("PATIENT DATA INPUT".center(50))
    print("=" * 50)
    
    # Sample data that should result in a CANCER prediction
    sample_cancerous_data = {
        'white_blood_cells': 16.37, 'red_blood_cells': 4.46,
        'hemoglobin': 13.60, 'platelets': 264.15,
        'cea': 7.75, 'ca125': 22.90, 'afp': 3.37, 'ca19_9': 83.07,
        'psa': 1.17, 'ca15_3': 18.02, 'ca27_29': 25.05,
        'ctcs': 45.0, 'ctdna': 19.97, 'rna_signature': 82.33
    }

    # Prompt user for data input method
    input_method = input("Enter 'sample' to use pre-defined sample data, or press Enter to input manually: ").strip().lower()

    if input_method == 'sample':
        print("Using sample patient data...")
        return sample_cancerous_data
    else:
        patient_data = {}
        print("\nPlease enter patient blood test values:")
        for key, description in PROMPT_FEATURES:
            value = input(f"Enter {description}: ")
            try:
                # Handle 'na' or empty strings
                if value.lower() in ['na', 'n/a', '']:
                    patient_data[key] = np.nan
                else:
                    patient_data[key] = float(value)
            except ValueError:
                print(f"Invalid input for {description}. Using default NaN.")
                patient_data[key] = np.nan
        return patient_data

def preprocess_patient_data(patient_data, model_features):
    """
    Prepares raw patient data into a format the model can use.
    Handles missing values and ensures feature order.
    """
    print("Preprocessing patient data...")
    
    # Create a DataFrame from the raw input, using the correct feature names
    df = pd.DataFrame([patient_data])
    
    # Ensure all model features are present, and fill missing values
    for feature in model_features:
        if feature not in df.columns:
            df[feature] = np.nan
            print(f"Added missing feature '{feature}' with default NaN value.")
            
    # Reorder columns to match the model's expectations
    df = df[model_features]
    
    # Fill any remaining NaN values with the mean (or a suitable value)
    # NOTE: A more robust system would use a pre-calculated mean from the training data.
    # For this script, we'll use a simple fillna
    df = df.fillna(df.mean(numeric_only=True))
    
    return df

def predict_and_explain(model, preprocessed_data, model_features):
    """
    Performs prediction and feature importance analysis.
    """
    # Prediction
    prediction = model.predict(preprocessed_data)[0]
    probabilities = model.predict_proba(preprocessed_data)[0]
    
    # Interpret prediction
    prediction_label = "CANCER" if prediction == 1 else "NOT CANCER"
    cancer_prob = probabilities[1]
    no_cancer_prob = probabilities[0]
    
    # Confidence and Risk Assessment
    confidence = max(probabilities)
    confidence_level = "HIGH" if confidence > 0.9 else ("MEDIUM" if confidence > 0.7 else "LOW")
    risk_assessment = "HIGH RISK" if cancer_prob > 0.5 else "LOW RISK"

    print("\n" + "=" * 50)
    print("CANCER PREDICTION RESULTS".center(50))
    print("=" * 50)
    print(f"🔬 PREDICTION: {prediction_label}")
    print(f"📊 CANCER PROBABILITY: {cancer_prob:.4f} ({cancer_prob*100:.2f}%)")
    print(f"📊 NO CANCER PROBABILITY: {no_cancer_prob:.4f} ({no_cancer_prob*100:.2f}%)")
    print(f"🎯 CONFIDENCE LEVEL: {confidence_level} ({confidence:.4f})")
    print(f"⚠️  RISK ASSESSMENT: {risk_assessment}")
    print("💡 RECOMMENDATION: " + ("Consult with an oncologist." if risk_assessment == "HIGH RISK" else "Continue routine monitoring"))
    
    # Feature Importance with SHAP
    print("\n" + "=" * 50)
    print("FEATURE IMPORTANCE ANALYSIS".center(50))
    print("=" * 50)
    try:
        # Load the original training data to train the SHAP explainer
        # UPDATED: Use the defined DATA_PATH
        df_train = pd.read_csv(DATA_PATH).drop(columns=['is_cancer_encoded', 'is_cancer', 'cancer_type', 'source'], errors='ignore')
        
        # Corrected SHAP Explainer
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(preprocessed_data)
        
        # FIX: The SHAP output is a list of arrays. Access the correct array.
        shap_values_for_prediction = shap_values[1] # For the 'cancer' class (index 1)
        
        # Plotting the SHAP values
        shap.initjs()
        shap.force_plot(
            explainer.expected_value[1], 
            shap_values_for_prediction, 
            preprocessed_data,
            feature_names=model_features,
            show=False
        )
        print("SHAP analysis plot generated. It may open in your browser or a new window.")
        
    except Exception as e:
        print(f"SHAP explanation failed: {e}")
        print("Continuing without SHAP analysis...")

# =================================================================
# MAIN EXECUTION
# =================================================================
def main():
    model, model_features = load_model_and_features()
    if model is None:
        return
        
    while True:
        print("\n" + "=" * 60)
        print("CANCER DETECTION SYSTEM".center(60))
        print("=" * 60)
        print("1. Single Patient Prediction")
        print("2. Batch Prediction from CSV (Not implemented yet)")
        print("3. Exit")
        
        choice = input("\nSelect option (1-3): ")
        
        if choice == '1':
            patient_data = get_patient_data()
            if patient_data:
                preprocessed_data = preprocess_patient_data(patient_data, model_features)
                predict_and_explain(model, preprocessed_data, model_features)
        elif choice == '2':
            print("This feature is not yet implemented.")
        elif choice == '3':
            print("Exiting...")
            break
        else:
            print("Invalid option. Please select 1, 2, or 3.")

if __name__ == "__main__":
    main()