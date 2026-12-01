import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox

# Load dataset
df = pd.read_csv("Skin_Analysis_Dataset_Sorted.csv")

# Drop irrelevant columns
drop_columns = ['Name', 'Address', 'Email', 'Phone', 'Age', 'Gender', 'Location', 'Unnamed: 17', 'Hydration Score']
df.drop(columns=[col for col in drop_columns if col in df.columns], inplace=True)

# Simplify Skin Concerns
df['Skin Concerns'] = df['Skin Concerns'].apply(lambda x: str(x).split(',')[0].strip().capitalize() if pd.notnull(x) else 'None')

# Ensure 'None' is available for Allergies
df['Allergies'] = df['Allergies'].replace('nan', 'None').fillna('None').astype(str)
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
model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
model.fit(X_train, y_train)

# GUI
class SkinTypeApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Skin Type Predictor")

        self.entries = {}
        row = 0
        for feature in X.columns:
            label = ttk.Label(root, text=feature.replace('_', ' '))
            label.grid(row=row, column=0, padx=5, pady=5, sticky='w')

            le = label_encoders.get(feature)
            if le:
                options = list(le.classes_)
                if feature == 'Allergies' and 'None' not in options:
                    options.append('None')
                combo = ttk.Combobox(root, values=options, state='readonly')
                if 'None' in options:
                    combo.set('None')
                else:
                    combo.current(0)
                combo.grid(row=row, column=1, padx=5, pady=5)
                self.entries[feature] = combo
            else:
                entry = ttk.Entry(root)
                entry.grid(row=row, column=1, padx=5, pady=5)
                self.entries[feature] = entry
            row += 1

        submit_btn = ttk.Button(root, text="Predict Skin Type", command=self.predict)
        submit_btn.grid(row=row, columnspan=2, pady=10)

    def predict(self):
        user_input = []
        for feature in X.columns:
            le = label_encoders.get(feature)
            widget = self.entries[feature]

            if le:
                val = widget.get()
                if val not in le.classes_:
                    val = 'None' if 'None' in le.classes_ else le.classes_[0]
                encoded = le.transform([val])[0]
                user_input.append(encoded)
            else:
                try:
                    num = float(widget.get())
                except ValueError:
                    num = 0.0
                user_input.append(num)

        input_df = pd.DataFrame([user_input], columns=X.columns)
        predicted = model.predict(input_df)[0]
        predicted_skin_type = target_encoder.inverse_transform([predicted])[0]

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

        tips = suggestions.get(predicted_skin_type, ["No suggestions found."])
        message = f"Your predicted skin type is: {predicted_skin_type}\n\nSkincare Tips:\n- " + "\n- ".join(tips)
        messagebox.showinfo("Prediction Result", message)


if __name__ == '__main__':
    root = tk.Tk()
    app = SkinTypeApp(root)
    root.mainloop()
