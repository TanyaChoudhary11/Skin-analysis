import torch
import torch.nn as nn
import numpy as np
from flask import Flask, request, jsonify

app = Flask(__name__)

# Define the model architecture (same as the one used during training)
class ImprovedSkinTypeClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(ImprovedSkinTypeClassifier, self).__init__()

        self.fc1 = nn.Linear(input_dim, 2048)
        self.bn1 = nn.BatchNorm1d(2048)
        self.dropout1 = nn.Dropout(0.6)

        self.fc2 = nn.Linear(2048, 1024)
        self.bn2 = nn.BatchNorm1d(1024)
        self.dropout2 = nn.Dropout(0.5)

        self.fc3 = nn.Linear(1024, 512)
        self.bn3 = nn.BatchNorm1d(512)
        self.dropout3 = nn.Dropout(0.4)

        self.fc4 = nn.Linear(512, num_classes)

        self.activation = nn.LeakyReLU()

    def forward(self, x):
        x = self.activation(self.bn1(self.fc1(x)))
        x = self.dropout1(x)
        x = self.activation(self.bn2(self.fc2(x)))
        x = self.dropout2(x)
        x = self.activation(self.bn3(self.fc3(x)))
        x = self.dropout3(x)
        out = self.fc4(x)
        return out

# Load trained model state dictionary
checkpoint = torch.load("best_model.pth")
num_classes = checkpoint["fc4.weight"].shape[0]  # Auto-detect number of classes

# Define input dimensions
input_dim = 18  # Adjust based on dataset

# Initialize model with correct number of classes
model = ImprovedSkinTypeClassifier(input_dim, num_classes)
model.load_state_dict(checkpoint)
model.eval()

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json  # Get input data in JSON format
    features = np.array(data['features']).reshape(1, -1)  # Reshape for model input
    features_tensor = torch.tensor(features, dtype=torch.float32)

    prediction = model(features_tensor).argmax().item()  # Get the predicted class
    return jsonify({"Skin Type": prediction})

if __name__ == '__main__':
    app.run(debug=True)
