import torch
import torch.nn as nn
import numpy as np
from flask import Flask, request, jsonify

app = Flask(__name__)

# Define the model architecture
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

# Define questions based on dataset columns
questions = [
    "How often does your skin feel oily? (1-5, 1=Never, 5=Always)",
    "Do you experience dry patches on your skin? (1-5, 1=Never, 5=Always)",
    "How often do you get acne? (1-5, 1=Never, 5=Always)",
    "Does your skin feel tight after washing? (1-5, 1=Never, 5=Always)",
    "How often do you need to use a moisturizer? (1-5, 1=Never, 5=Always)"
]

@app.route('/questions', methods=['GET'])
def get_questions():
    return jsonify({"questions": questions})

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json  # Get user answers in JSON format
    answers = data['answers']  # Expecting a list of numerical answers

    if len(answers) != len(questions):
        return jsonify({"error": "Incorrect number of answers provided."})
    
    features = np.array(answers).reshape(1, -1)  # Reshape for model input
    features_tensor = torch.tensor(features, dtype=torch.float32)

    prediction = model(features_tensor).argmax().item()  # Get the predicted class
    
    # Define skin type labels
    skin_types = ["Oily", "Dry", "Combination", "Normal", "Sensitive"]  # Adjust according to dataset
    predicted_skin_type = skin_types[prediction] if prediction < len(skin_types) else "Unknown"

    return jsonify({"Skin Type": predicted_skin_type})

if __name__ == '__main__':
    app.run(debug=True)
