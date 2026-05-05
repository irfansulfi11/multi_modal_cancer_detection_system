import numpy as np
import pandas as pd

def generate_synthetic_cbc(n_normal=1000, n_cancer=1000, random_state=42):
    np.random.seed(random_state)

    # --------------------
    # Healthy patients
    # --------------------
    normal_data = {
        "WBC": np.random.normal(7, 1.5, n_normal).clip(4, 11),
        "RBC": np.random.normal(5, 0.4, n_normal).clip(4.2, 6.0),
        "Hemoglobin": np.random.normal(14.5, 1.0, n_normal).clip(12, 17.5),
        "Platelets": np.random.normal(250, 50, n_normal).clip(150, 450),

        "CEA": np.random.normal(2, 0.5, n_normal).clip(0, 5),
        "CA125": np.random.normal(20, 7, n_normal).clip(0, 35),
        "AFP": np.random.normal(5, 2, n_normal).clip(0, 10),
        "CA19_9": np.random.normal(20, 8, n_normal).clip(0, 37),
        "PSA": np.random.normal(2, 1, n_normal).clip(0, 4),
        "CA15_3": np.random.normal(15, 5, n_normal).clip(0, 30),
        "CA27_29": np.random.normal(15, 5, n_normal).clip(0, 30),

        "CTCs": np.random.poisson(0.5, n_normal),
        "ctDNA": np.random.uniform(0, 0.5, n_normal),
        "RNA_Signature": np.random.normal(20, 5, n_normal).clip(0, 40),

        "Label": ["Healthy"] * n_normal,
        "Cancer_Type": ["None"] * n_normal
    }

    # --------------------
    # Cancer patients (split into subtypes)
    # --------------------
    cancer_types = ["Breast", "Prostate", "Liver", "Ovarian", "Colorectal"]
    samples_per_type = n_cancer // len(cancer_types)

    cancer_records = []

    for ctype in cancer_types:
        for i in range(samples_per_type):
            # Base CBC
            wbc = np.random.normal(15, 4) if np.random.rand() > 0.3 else np.random.normal(3, 1)  # leukocytosis or leukopenia
            rbc = np.random.normal(4, 0.6)
            hemoglobin = rbc * np.random.normal(2.8, 0.3)  # correlation with RBC
            platelets = np.random.normal(400, 120)

            # Tumor markers depend on cancer type
            if ctype == "Breast":
                CEA = np.random.normal(10, 5)
                CA125 = np.random.normal(25, 10)
                AFP = np.random.normal(5, 2)
                CA19_9 = np.random.normal(25, 10)
                PSA = np.random.normal(2, 1)
                CA15_3 = np.random.normal(80, 30)
                CA27_29 = np.random.normal(70, 30)
            elif ctype == "Prostate":
                CEA = np.random.normal(5, 2)
                CA125 = np.random.normal(20, 8)
                AFP = np.random.normal(5, 2)
                CA19_9 = np.random.normal(20, 10)
                PSA = np.random.normal(25, 15)
                CA15_3 = np.random.normal(20, 8)
                CA27_29 = np.random.normal(20, 8)
            elif ctype == "Liver":
                CEA = np.random.normal(5, 2)
                CA125 = np.random.normal(20, 8)
                AFP = np.random.normal(300, 200)
                CA19_9 = np.random.normal(30, 15)
                PSA = np.random.normal(2, 1)
                CA15_3 = np.random.normal(20, 8)
                CA27_29 = np.random.normal(20, 8)
            elif ctype == "Ovarian":
                CEA = np.random.normal(10, 5)
                CA125 = np.random.normal(200, 100)
                AFP = np.random.normal(5, 2)
                CA19_9 = np.random.normal(40, 20)
                PSA = np.random.normal(2, 1)
                CA15_3 = np.random.normal(25, 10)
                CA27_29 = np.random.normal(25, 10)
            elif ctype == "Colorectal":
                CEA = np.random.normal(25, 15)
                CA125 = np.random.normal(30, 15)
                AFP = np.random.normal(5, 2)
                CA19_9 = np.random.normal(150, 80)
                PSA = np.random.normal(2, 1)
                CA15_3 = np.random.normal(25, 10)
                CA27_29 = np.random.normal(25, 10)

            # Circulating tumor components
            CTCs = np.random.poisson(50)
            ctDNA = np.random.uniform(1, 20)
            RNA = np.random.normal(70, 15)

            record = {
                "WBC": np.clip(wbc, 2, 40),
                "RBC": np.clip(rbc, 2.5, 5.5),
                "Hemoglobin": np.clip(hemoglobin, 6, 17),
                "Platelets": np.clip(platelets, 50, 1000),

                "CEA": np.clip(CEA, 0, 100),
                "CA125": np.clip(CA125, 0, 500),
                "AFP": np.clip(AFP, 0, 2000),
                "CA19_9": np.clip(CA19_9, 0, 1000),
                "PSA": np.clip(PSA, 0, 100),
                "CA15_3": np.clip(CA15_3, 0, 500),
                "CA27_29": np.clip(CA27_29, 0, 500),

                "CTCs": np.clip(CTCs, 1, 2000),
                "ctDNA": ctDNA,
                "RNA_Signature": np.clip(RNA, 40, 100),

                "Label": "Cancer",
                "Cancer_Type": ctype
            }

            cancer_records.append(record)

    df_normal = pd.DataFrame(normal_data)
    df_cancer = pd.DataFrame(cancer_records)
    df = pd.concat([df_normal, df_cancer], ignore_index=True)

    # Shuffle dataset
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    return df


# --------------------
# Example: Generate 10,000 samples (balanced)
# --------------------
df = generate_synthetic_cbc(n_normal=5000, n_cancer=5000)

print(df.head())
print("\nDataset shape:", df.shape)

# Save to CSV
df.to_csv("synthetic_cbc_dataset_with_types.csv", index=False)
