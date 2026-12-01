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
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
data = pd.read_csv('dataset.csv')
print(data.head())
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    return text
data['clean_comment'] = data['Comment'].apply(clean_text)
MAX_NUM_WORDS = 10000
MAX_SEQUENCE_LENGTH = 100
EMBEDDING_DIM = 100
all_text = ' '.join(data['clean_comment'])
words = all_text.split()
word_counts = Counter(words)
vocab = [word for word, count in word_counts.most_common(MAX_NUM_WORDS - 2)]  # reserving 2 for PAD and OOV
word2idx = {word: idx + 2 for idx, word in enumerate(vocab)}
word2idx["<PAD>"] = 0
word2idx["<OOV>"] = 1
idx2word = {idx: word for word, idx in word2idx.items()}
def texts_to_sequences(texts):
    sequences = []
    for text in texts:
        seq = []
        for word in text.split():
            if word in word2idx:
                seq.append(word2idx[word])
            else:
                seq.append(word2idx["<OOV>"])
        sequences.append(seq)
    return sequences

sequences = texts_to_sequences(data['clean_comment'])
def pad_sequences_custom(sequences, maxlen):
    padded_sequences = np.zeros((len(sequences), maxlen), dtype=int)
    for i, seq in enumerate(sequences):
        if len(seq) > maxlen:
            padded_sequences[i] = np.array(seq[:maxlen])
        else:
            padded_sequences[i, :len(seq)] = np.array(seq)
    return padded_sequences

X = pad_sequences_custom(sequences, MAX_SEQUENCE_LENGTH)
print("Sample padded sequences:")
print(X[:5])
label_encoder = LabelEncoder()
integer_labels = label_encoder.fit_transform(data['Categorie'])
y = torch.tensor(integer_labels, dtype=torch.long)
print("Classes:", label_encoder.classes_)
print("Sample encoded labels:", y[:5])
class EmotionDataset(Dataset):
    def __init__(self, comments, labels):
        self.comments = torch.tensor(comments, dtype=torch.long)
        self.labels = labels

    def __len__(self):
        return len(self.comments)

    def __getitem__(self, idx):
        return self.comments[idx], self.labels[idx]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
train_dataset = EmotionDataset(X_train, y_train)
test_dataset = EmotionDataset(X_test, y_test)
BATCH_SIZE = 32
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
print(f"Training samples: {len(train_dataset)}")
print(f"Testing samples: {len(test_dataset)}")

class EmotionCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_classes, padding_idx=0):
        super(EmotionCNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.conv1 = nn.Conv1d(in_channels=embed_dim, out_channels=128, kernel_size=5)
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.conv2 = nn.Conv1d(in_channels=128, out_channels=64, kernel_size=5)
        self.dropout = nn.Dropout(0.5)
        conv_output_length = (MAX_SEQUENCE_LENGTH - 4) // 2 - 4
        self.fc1 = nn.Linear(64 * conv_output_length, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        # x: [batch_size, max_seq_length]
        x = self.embedding(x)  # [batch_size, max_seq_length, embed_dim]
        x = x.permute(0, 2, 1)  # [batch_size, embed_dim, max_seq_length]
        x = F.relu(self.conv1(x))  # [batch_size, 128, L]
        x = self.pool(x)           # [batch_size, 128, L/2]
        x = F.relu(self.conv2(x))  # [batch_size, 64, L']
        x = self.pool(x)            # [batch_size, 64, L'/2]
        x = x.view(x.size(0), -1)  # Flatten
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)             # [batch_size, num_classes]
        return x

VOCAB_SIZE = len(word2idx)
NUM_CLASSES = len(label_encoder.classes_)
model = EmotionCNN(vocab_size=VOCAB_SIZE, embed_dim=EMBEDDING_DIM, num_classes=NUM_CLASSES)
print(model)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

EPOCHS = 10

for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0
    epoch_correct = 0
    total = 0

    loop = tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS}', leave=False)
    for batch_X, batch_y in loop:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item() * batch_X.size(0)
        _, predicted = torch.max(outputs, 1)
        epoch_correct += (predicted == batch_y).sum().item()
        total += batch_y.size(0)

        loop.set_postfix(loss=loss.item(), accuracy=(predicted == batch_y).sum().item() / batch_y.size(0))

    epoch_loss /= len(train_dataset)
    epoch_accuracy = epoch_correct / total
    model.eval()
    val_loss = 0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for val_X, val_y in test_loader:
            val_X, val_y = val_X.to(device), val_y.to(device)
            outputs = model(val_X)
            loss = criterion(outputs, val_y)

            val_loss += loss.item() * val_X.size(0)
            _, predicted = torch.max(outputs, 1)
            val_correct += (predicted == val_y).sum().item()
            val_total += val_y.size(0)

    val_loss /= len(test_dataset)
    val_accuracy = val_correct / val_total

    print(f'Epoch [{epoch+1}/{EPOCHS}] Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_accuracy:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_accuracy:.4f}')
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for batch_X, batch_y in test_loader:
        batch_X = batch_X.to(device)
        outputs = model(batch_X)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch_y.numpy())

print("Classification Report:")
print(classification_report(all_labels, all_preds, target_names=label_encoder.classes_))
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_, cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()

def predict_emotion(comment, model, word2idx, label_encoder, max_len=MAX_SEQUENCE_LENGTH):
    model.eval()
    comment = clean_text(comment)
    seq = []
    for word in comment.split():
        if word in word2idx:
            seq.append(word2idx[word])
        else:
            seq.append(word2idx["<OOV>"])
    if len(seq) > max_len:
        seq = seq[:max_len]
    else:
        seq += [word2idx["<PAD>"]] * (max_len - len(seq))
    seq = torch.tensor(seq, dtype=torch.long).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(seq)
        _, pred = torch.max(output, 1)
    emotion = label_encoder.inverse_transform(pred.cpu().numpy())[0]
    return emotion

