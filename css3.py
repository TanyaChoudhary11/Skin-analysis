# Import required libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import GridSearchCV

# ✅ Load the dataset
file_path = "D:/python programms/project/Skin_Analysis_Dataset_Augmented.csv"
df = pd.read_csv(file_path)
print(f"✅ Loaded file from: {file_path}")

# ✅ Drop unnecessary or empty columns
df.dropna(axis=1, how='all', inplace=True)
print(f"✅ Columns after dropping empty: {df.columns.tolist()}")

# ✅ Fill missing values with forward fill
df.ffill(inplace=True)
print(f"✅ Total NaN values after ffill: {df.isnull().sum().sum()}")

# ✅ Separate categorical and numeric columns
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
print(f"✅ Categorical columns: {categorical_cols}")
print(f"✅ Numeric columns: {numeric_cols}")

# ✅ Label encoding for target variable 'Skin Type'
label_encoder = LabelEncoder()
df['Skin Type'] = label_encoder.fit_transform(df['Skin Type'])
print(f"✅ Label encoding complete. Class labels: {label_encoder.classes_}")

# ✅ One-hot encoding for categorical columns except 'Name'
encoder = OneHotEncoder(drop='first', sparse_output=False)
X_categorical = pd.DataFrame(encoder.fit_transform(df[categorical_cols[:-1]]))
X_categorical.columns = encoder.get_feature_names_out(categorical_cols[:-1])

# ✅ Combine numerical and encoded categorical features
X_final = pd.concat([X_categorical, df[numeric_cols]], axis=1)
y_final = df['Skin Type']

print(f"✅ One-hot encoding completed with shape: {X_final.shape}")
print(f"✅ Final data shape after encoding and scaling: {X_final.shape}")

# ✅ Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_final)

# ✅ Apply SMOTE to balance classes
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_scaled, y_final)
print(f"✅ Shape after SMOTE: {X_resampled.shape}, {y_resampled.shape}")

# ✅ Apply PCA to reduce dimensions
pca = PCA(n_components=20)
X_pca = pca.fit_transform(X_resampled)
print(f"✅ Shape after PCA: {X_pca.shape}")

# ✅ Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X_pca, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled)

# ✅ Hyperparameter tuning with GridSearchCV
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [5, 10, 15],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

# ✅ Initialize Random Forest Classifier
rf_model = RandomForestClassifier(random_state=42)

# ✅ Apply GridSearchCV for best parameters
grid_search = GridSearchCV(estimator=rf_model, param_grid=param_grid, cv=3, n_jobs=-1, verbose=2)
grid_search.fit(X_train, y_train)

# ✅ Get best model
best_model = grid_search.best_estimator_
print(f"✅ Best model parameters: {grid_search.best_params_}")

# ✅ Train the best model on training data
best_model.fit(X_train, y_train)

# ✅ Predictions on test data
y_pred = best_model.predict(X_test)

# ✅ Evaluate model performance
print("\n✅ Model Evaluation:")
print(classification_report(y_test, y_pred))
print(f"✅ Final Accuracy on Test Set: {accuracy_score(y_test, y_pred) * 100:.2f}%")

# ✅ Inverse transform predicted labels to original classes
y_pred_labels = label_encoder.inverse_transform(y_pred)
y_test_labels = label_encoder.inverse_transform(y_test)

# ✅ Final result
print("\n✅ Final Classification Report (with original labels):")
print(classification_report(y_test_labels, y_pred_labels))
