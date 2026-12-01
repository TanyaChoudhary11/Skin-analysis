import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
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

# Apply Cleaning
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

# Convert Text to Sequences
def texts_to_sequences(texts):
    return [[word2idx.get(word, word2idx["<OOV>"]) for word in text.split()] for text in texts]

sequences = texts_to_sequences(data['clean_concerns'])

# Padding Function
def pad_sequences_custom(sequences, maxlen):
    padded_sequences = np.zeros((len(sequences), maxlen), dtype=int)
    for i, seq in enumerate(sequences):
        padded_sequences[i, :min(len(seq), maxlen)] = np.array(seq[:maxlen])
    return padded_sequences

X = pad_sequences_custom(sequences, MAX_SEQUENCE_LENGTH)

# Encode Labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(data['Skin Problems'])
y = torch.tensor(y, dtype=torch.long)

# Dataset Class
class SkinDataset(Dataset):
    def __init__(self, comments, labels):
        self.comments = comments  # Keep as numpy array
        self.labels = labels

    def __len__(self):
        return len(self.comments)

    def __getitem__(self, idx):
        comment = torch.tensor(self.comments[idx], dtype=torch.long)  # Convert to tensor inside __getitem__
        label = self.labels[idx]
        return comment, label

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
train_dataset = SkinDataset(X_train, y_train)
test_dataset = SkinDataset(X_test, y_test)

# DataLoader
BATCH_SIZE = 32
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# CNN Model with Pre-trained Embeddings (GloVe)
class SkinCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_classes, padding_idx=0, pretrained_embeddings=None):
        super(SkinCNN, self).__init__()
        # Use pre-trained embeddings if available
        if pretrained_embeddings is not None:
            self.embedding = nn.Embedding.from_pretrained(pretrained_embeddings, padding_idx=padding_idx)
        else:
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        
        self.conv1 = nn.Conv1d(in_channels=embed_dim, out_channels=128, kernel_size=5)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv1d(in_channels=128, out_channels=64, kernel_size=5)
        self.dropout = nn.Dropout(0.5)

        # Calculate correct conv output size
        conv_output_length = ((MAX_SEQUENCE_LENGTH - 4) // 2 - 4) // 2
        self.fc1 = nn.Linear(64 * conv_output_length, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.embedding(x)
        x = x.permute(0, 2, 1)
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# Load GloVe Embeddings (e.g., 100d vectors)
def load_glove_embeddings(glove_file, word2idx, embed_dim=100):
    embeddings = np.random.randn(len(word2idx), embed_dim)
    word_vectors = {}
    with open(glove_file, 'r', encoding='utf-8') as f:
        for line in f:
            split_line = line.strip().split()
            word = split_line[0]
            vector = np.array([float(val) for val in split_line[1:]])
            word_vectors[word] = vector
    for word, idx in word2idx.items():
        if word in word_vectors:
            embeddings[idx] = word_vectors[word]
        else:
            embeddings[idx] = np.random.randn(embed_dim)  # <OOV> or <PAD> tokens
    return torch.tensor(embeddings, dtype=torch.float)

# Initialize Model
VOCAB_SIZE = len(word2idx)
NUM_CLASSES = len(label_encoder.classes_)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SkinCNN(vocab_size=VOCAB_SIZE, embed_dim=EMBEDDING_DIM, num_classes=NUM_CLASSES, pretrained_embeddings=glove_embeddings).to(device)

# Loss & Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# Training Loop
EPOCHS = 10
for epoch in range(EPOCHS):
    model.train()
    epoch_loss, epoch_correct, total = 0, 0, 0
    loop = tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS}', leave=False)
    for batch_X, batch_y in loop:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        batch_X = batch_X.long()
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item() * batch_X.size(0)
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
    for batch_X, batch_y in test_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        batch_X = batch_X.long()
        outputs = model(batch_X)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch_y.cpu().numpy())

print(classification_report(all_labels, all_preds, target_names=label_encoder.classes_))

