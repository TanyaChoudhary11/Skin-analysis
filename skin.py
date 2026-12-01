import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import re
from tqdm import tqdm
from sklearn.metrics import classification_report

# Load dataset
data = pd.read_csv('Skin_Analysis_Dataset_Augmented.csv')

# Drop missing values
data = data.dropna(subset=['Skin Concerns', 'Skin Problems'])

# Text Cleaning Function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    return text

data['clean_concerns'] = data['Skin Concerns'].apply(clean_text)

# Prepare Vocabulary
MAX_NUM_WORDS = 10000
MAX_SEQUENCE_LENGTH = 100
EMBEDDING_DIM = 100
all_text = ' '.join(data['clean_concerns'])
words = all_text.split()
word_counts = Counter(words)
vocab = [word for word, count in word_counts.most_common(MAX_NUM_WORDS - 2)]
word2idx = {word: idx + 2 for idx, word in enumerate(vocab)}
word2idx["<PAD>"] = 0
word2idx["<OOV>"] = 1

def texts_to_sequences(texts):
    return [[word2idx.get(word, word2idx["<OOV>"]) for word in text.split()] for text in texts]

sequences = texts_to_sequences(data['clean_concerns'])

def pad_sequences_custom(sequences, maxlen):
    padded_sequences = np.zeros((len(sequences), maxlen), dtype=int)
    for i, seq in enumerate(sequences):
        padded_sequences[i, :min(len(seq), maxlen)] = np.array(seq[:maxlen])
    return padded_sequences

X_text = pad_sequences_custom(sequences, MAX_SEQUENCE_LENGTH)

# Handling Missing Numerical Features
num_features = ['Water Intake', 'Sleep Hours']
for feature in num_features:
    if feature not in data.columns:
        data[feature] = 0  # Assign default value if column is missing

scaler = StandardScaler()
X_num = scaler.fit_transform(data[num_features].fillna(0))

# Encode Labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(data['Skin Problems'])
y = torch.tensor(y, dtype=torch.long)

# Dataset Class
class SkinDataset(Dataset):
    def __init__(self, text_data, num_data, labels):
        self.text_data = torch.tensor(text_data, dtype=torch.long)
        self.num_data = torch.tensor(num_data, dtype=torch.float32)
        self.labels = labels
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.text_data[idx], self.num_data[idx], self.labels[idx]

X_train_text, X_test_text, X_train_num, X_test_num, y_train, y_test = train_test_split(X_text, X_num, y, test_size=0.2, random_state=42, stratify=y)
train_dataset = SkinDataset(X_train_text, X_train_num, y_train)
test_dataset = SkinDataset(X_test_text, X_test_num, y_test)

# DataLoader
BATCH_SIZE = 32
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Model
class SkinNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_classes, num_features, padding_idx=0):
        super(SkinNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.fc_text = nn.Linear(embed_dim * MAX_SEQUENCE_LENGTH, 128)
        self.fc_num = nn.Linear(num_features, 32)
        self.fc_combined = nn.Linear(160, num_classes)
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, text, num):
        text = self.embedding(text).view(text.size(0), -1)
        text = F.relu(self.fc_text(text))
        num = F.relu(self.fc_num(num))
        combined = torch.cat((text, num), dim=1)
        combined = self.dropout(combined)
        return self.fc_combined(combined)

VOCAB_SIZE = len(word2idx)
NUM_CLASSES = len(label_encoder.classes_)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SkinNN(vocab_size=VOCAB_SIZE, embed_dim=EMBEDDING_DIM, num_classes=NUM_CLASSES, num_features=len(num_features)).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# Training Loop
EPOCHS = 10
for epoch in range(EPOCHS):
    model.train()
    epoch_loss, epoch_correct, total = 0, 0, 0
    loop = tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS}', leave=False)
    for batch_text, batch_num, batch_y in loop:
        batch_text, batch_num, batch_y = batch_text.to(device), batch_num.to(device), batch_y.to(device)
        optimizer.zero_grad()
        outputs = model(batch_text, batch_num)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item() * batch_text.size(0)
        _, predicted = torch.max(outputs, 1)
        epoch_correct += (predicted == batch_y).sum().item()
        total += batch_y.size(0)
    epoch_loss /= len(train_dataset)
    epoch_accuracy = epoch_correct / total
    print(f'Epoch [{epoch+1}/{EPOCHS}] Loss: {epoch_loss:.4f} Acc: {epoch_accuracy:.4f}')

# Model Evaluation
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for batch_text, batch_num, batch_y in test_loader:
        batch_text, batch_num, batch_y = batch_text.to(device), batch_num.to(device), batch_y.to(device)
        outputs = model(batch_text, batch_num)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch_y.cpu().numpy())

print(classification_report(all_labels, all_preds, target_names=label_encoder.classes_))
