import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_and_prepare(csv_path="data/mental_health2425v8in.csv"):
    df = pd.read_csv(csv_path)

    # --- Race columns: skip-logic multi-select -> missing means "not selected" ---
    race_cols = ['race_1', 'race_2', 'race_3', 'race_4', 'race_5', 'race_6']
    for col in race_cols:
        df[col] = df[col].notna().astype(int)

    # --- ACHA services 1-3: skip-logic -> missing means "not applicable" ---
    acha_services_cols = ['acha_services_1', 'acha_services_2', 'acha_services_3']
    for col in acha_services_cols:
        df[col] = df[col].fillna('N/A')

    # --- International: 1 real missing value -> impute with mode ---
    df['international'] = df['international'].fillna(df['international'].mode()[0])

    # --- Binary categorical encoding ---
    df['sex'] = df['sex'].map({'Male': 0, 'Female': 1})
    df['fulltime'] = df['fulltime'].map({'No': 0, 'Yes': 1})
    df['international'] = df['international'].map({'No': 0, 'Yes': 1})

    # --- Ordinal encoding for general_health ---
    health_order = {'Poor': 0, 'Fair': 1, 'Good': 2, 'Very Good': 3, 'Excellent': 4}
    df['general_health'] = df['general_health'].map(health_order)

    # --- Target: phq9_severity, ordinal 5-class (used only to build the tiered target) ---
    severity_order = {
        'Minimal depression': 0, 'Mild depression': 1, 'Moderate depression': 2,
        'Moderately severe depression': 3, 'Severe depression': 4
    }
    df['phq9_severity_encoded'] = df['phq9_severity'].map(severity_order)

    # --- ACHA services N/A columns: label encode (N/A/No/Yes -> 0/1/2) ---
    for col in acha_services_cols:
        le = LabelEncoder()
        df[col + '_enc'] = le.fit_transform(df[col])

    # --- ACHA frequency columns: ordinal encode ---
    freq_order = {'Never': 0, '1-2 times': 1, '3-4 times': 2, '5-6 times': 3,
                  '7-8 times': 4, '9-10 times': 5, '11 or more times': 6}
    times_cols = [f'acha_12months_times_{i}' for i in range(1, 8)]
    for col in times_cols:
        df[col] = df[col].map(freq_order)

    # --- Drop leakage columns: everything PHQ-9 derived (target uses these directly) ---
    phq9_cols_to_drop = [c for c in df.columns if c.startswith('phq9_')]
    df_model = df.drop(columns=phq9_cols_to_drop)

    # --- Drop GAD-7 character columns, keep only the NUM versions (already 0-3 ordinal) ---
    df_model = df_model.drop(columns=['gad7_1', 'gad7_2', 'gad7_3', 'gad7_4', 'gad7_5', 'gad7_6', 'gad7_7'])

    # --- Drop gad7_severity: duplicate text-label version of gad7_COMP ---
    df_model = df_model.drop(columns=['gad7_severity'])

    # --- Drop raw ACHA services text columns, keep the _enc versions ---
    df_model = df_model.drop(columns=acha_services_cols)

    # --- Drop acha_12months_any_X raw text (keep the NUM versions) ---
    df_model = df_model.drop(columns=[f'acha_12months_any_{i}' for i in range(1, 30)])

    # --- acha_depression: encode Yes/No ---
    df_model['acha_depression'] = df_model['acha_depression'].map({'No': 0, 'Yes': 1})

    # --- state_1: high-cardinality categorical (48 states) -> drop for now ---
    df_model = df_model.drop(columns=['state_1'])

    X = df_model.copy()

    # --- Tier the 5-class severity into 3 risk bands ---
    tier_map = {0: 0, 1: 0, 2: 1, 3: 2, 4: 2}  # Minimal/Mild->Low, Moderate->Moderate, Mod.severe/Severe->High
    y_tiered = df['phq9_severity_encoded'].map(tier_map)

    return X, y_tiered


if __name__ == "__main__":
    X, y_tiered = load_and_prepare()
    print("X shape:", X.shape)
    print("\ny_tiered distribution:")
    print(y_tiered.value_counts().sort_index())
    print("\nColumns:")
    print(list(X.columns))