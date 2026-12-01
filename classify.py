# Import libraries
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from imblearn.over_sampling import SMOTE
from sklearn.utils.class_weight import compute_class_weight
from torch.optim.lr_scheduler import OneCycleLR
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
import warnings

warnings.filterwarnings('ignore')

# Load dataset
df = pd.read_csv('Skin_Analysis_Dataset_Augmented.csv')
df = df.drop(columns=['Name', 'Location'])  # Drop unnecessary columns

# Label encode categorical columns
label_encoders = {}
for column in df.select_dtypes(include=['object']).columns:
    if column != 'Skin Type':
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        label_encoders[column] = le

# Encode target variable
target_encoder = LabelEncoder()
df['Skin Type'] = target_encoder.fit_transform(df['Skin Type'])

# Split data into features and target
X = df.drop(columns=['Skin Type']).values
y = df['Skin Type'].values

# Handle missing values before applying SMOTE
imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(X)

# Feature selection - Select top 35 features
feature_selector = SelectKBest(score_func=f_classif, k=35)
X_selected = feature_selector.fit_transform(X, y)

# Apply SMOTE to handle class imbalance
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_selected, y)

print(f'✅ Class distribution after SMOTE: {dict(pd.Series(y_resampled).value_counts())}')

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled)

# Standardize the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Convert to PyTorch tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

# Create DataLoader for training
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)

# Define class weights for CrossEntropy
class_weights = compute_class_weight('balanced', classes=np.unique(y_resampled), y=y_resampled)
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)


# Optimized Model with Extra Layer and Dropout
class ImprovedSkinTypeClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(ImprovedSkinTypeClassifier, self).__init__()

        self.fc1 = nn.Linear(input_dim, 2048)
        self.bn1 = nn.BatchNorm1d(2048)
        self.dropout1 = nn.Dropout(0.5)

        self.fc2 = nn.Linear(2048, 1024)
        self.bn2 = nn.BatchNorm1d(1024)
        self.dropout2 = nn.Dropout(0.4)

        self.fc3 = nn.Linear(1024, 512)
        self.bn3 = nn.BatchNorm1d(512)
        self.dropout3 = nn.Dropout(0.3)

        self.fc4 = nn.Linear(512, 256)
        self.bn4 = nn.BatchNorm1d(256)
        self.dropout4 = nn.Dropout(0.2)

        self.fc5 = nn.Linear(256, num_classes)

        self.activation = nn.ReLU()

    def forward(self, x):
        x = self.activation(self.bn1(self.fc1(x)))
        x = self.dropout1(x)

        x = self.activation(self.bn2(self.fc2(x)))
        x = self.dropout2(x)

        x = self.activation(self.bn3(self.fc3(x)))
        x = self.dropout3(x)

        x = self.activation(self.bn4(self.fc4(x)))
        x = self.dropout4(x)

        out = self.fc5(x)
        return out


# Model parameters
input_dim = X_train.shape[1]
num_classes = len(np.unique(y))

# Instantiate model
model = ImprovedSkinTypeClassifier(input_dim, num_classes)

# Loss function and optimizer
criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)

# OneCycleLR Scheduler
scheduler = OneCycleLR(optimizer, max_lr=0.0005, epochs=300, steps_per_epoch=len(train_loader))

# Early stopping parameters
patience = 30
best_accuracy = 0.0
counter = 0

# Training loop
num_epochs = 300
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for X_batch, y_batch in train_loader:
        y_pred = model(X_batch)
        loss = criterion(y_pred, y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    # Validation
    model.eval()
    with torch.no_grad():
        val_outputs = model(X_test_tensor)
        val_loss = criterion(val_outputs, y_test_tensor).item()
        accuracy = (torch.argmax(val_outputs, dim=1) == y_test_tensor).float().mean().item()

    scheduler.step()

    # Save best model
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        torch.save(model.state_dict(), "best_model.pth")
        counter = 0
    else:
        counter += 1

    # Print epoch results
    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {running_loss / len(train_loader):.4f}, Val Loss: {val_loss:.4f}, Accuracy: {accuracy * 100:.2f}%')

    # Early stopping
    if counter >= patience:
        print(f'⏹ Early stopping at epoch {epoch + 1}')
        break

# Load best model
model.load_state_dict(torch.load("best_model.pth"))
print(f'✅ Final Accuracy on Test Set: {best_accuracy * 100:.2f}%')
