import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import numpy as np

# Load dataset
df = pd.read_csv("Skin_Analysis_Dataset_Sorted.csv")

# Drop irrelevant columns
drop_columns = ['Name', 'Address', 'Email', 'Phone', 'Age', 'Gender', 'Location', 'Unnamed: 17', 'Hydration Score']
df.drop(columns=[col for col in drop_columns if col in df.columns], inplace=True)

# Simplify Skin Concerns
if 'Skin Concerns' in df.columns:
    df['Skin Concerns'] = df['Skin Concerns'].apply(lambda x: str(x).split(',')[0].strip() if pd.notnull(x) else 'None')

# Ensure 'None' is available for Allergies
if 'Allergies' in df.columns:
    df['Allergies'] = df['Allergies'].replace('nan', 'None').fillna('None')
    df['Allergies'] = df['Allergies'].astype(str)
    df['Allergies'] = df['Allergies'].apply(lambda x: 'None' if x.strip().lower() == 'none' else x)
    df.loc[df['Allergies'] == '', 'Allergies'] = 'None'

# Encode categorical features
label_encoders = {}
for col in df.columns:
    if df[col].dtype == 'object' and col != 'Skin Type':
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

# Encode target
target_encoder = LabelEncoder()
df['Skin Type'] = target_encoder.fit_transform(df['Skin Type'])

# Split features and target
X = df.drop('Skin Type', axis=1)
y = df['Skin Type']

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Collect user input dynamically from all feature columns
print("\n\n📋 Please answer the following questions:\n")
user_input = []

for feature in X.columns:
    le = label_encoders.get(feature)

    if le:  # categorical
        options = list(le.classes_)
        if feature == 'Allergies' and 'None' not in options:
            options.append('None')
        print(f"Options for {feature}: {options}")
        ans = input(f"{feature.replace('_', ' ')}: ").strip().lower()

        matched = next((opt for opt in options if opt.lower() == ans), None)
        if matched:
            encoded = le.transform([matched])[0]
        else:
            default_val = 'None' if 'None' in options else options[0]
            print(f"⚠️ Could not match input. Using default: '{default_val}'")
            encoded = le.transform([default_val])[0]

        user_input.append(encoded)

    else:  # numeric
        ans = input(f"{feature.replace('_', ' ')} (numeric): ")
        try:
            val = float(ans)
        except ValueError:
            print("⚠️ Invalid number. Defaulting to 0.")
            val = 0
        user_input.append(val)

# Make prediction
input_df = pd.DataFrame([user_input], columns=X.columns)
predicted = model.predict(input_df)[0]
predicted_skin_type = target_encoder.inverse_transform([predicted])[0]

print(f"\n✅ Your predicted skin type is: **{predicted_skin_type}**")

# Skincare suggestions
suggestions = {
    "Oily": [
        "Use oil-free cleansers and moisturizers.",
        "Use clay masks once a week.",
        "Avoid over-washing your face."
    ],
    "Dry": [
        "Use hydrating serums and thick moisturizers.",
        "Avoid hot showers.",
        "Use a humidifier in dry weather."
    ],
    "Combination": [
        "Use different products for T-zone and cheeks.",
        "Balance hydration and oil control.",
        "Exfoliate 2-3 times a week."
    ],
    "Normal": [
        "Stick to a basic skincare routine.",
        "Hydrate regularly.",
        "Protect with sunscreen."
    ],
    "Sensitive": [
        "Use fragrance-free, hypoallergenic products.",
        "Patch test new products.",
        "Use calming ingredients like chamomile or aloe."
    ]
}

print("\n💡 Suggested skincare tips:")
for tip in suggestions.get(predicted_skin_type, ["No suggestions found."]):
    print(f"- {tip}")
