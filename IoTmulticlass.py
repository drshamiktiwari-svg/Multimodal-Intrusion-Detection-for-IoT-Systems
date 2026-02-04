# -*- coding: utf-8 -*-
"""
Multiclass IDS Multimodal Model (No Grouping)
@author: shami
"""

import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    roc_curve, auc, precision_recall_curve, average_precision_score
)
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import Dataset, DataLoader
from imblearn.over_sampling import SMOTE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


BASE_PATH = r"C:\datasetiot"
IOT_PATH = os.path.join(BASE_PATH, "iot")
NETWORK_PATH = os.path.join(BASE_PATH, "network")
OS_PATH = os.path.join(BASE_PATH, "os")

POSSIBLE_LABEL_COLUMNS = ["attack_type", "type", "Attack", "Class", "label"]

def load_folder(folder_path, source_name):
    dfs = []
    for file in os.listdir(folder_path):
        path = os.path.join(folder_path, file)
        if file.endswith(".csv"):
            df = pd.read_csv(path, low_memory=False)
            df["data_source"] = source_name
            dfs.append(df)
            print(f"Loaded: {file} | {df.shape}")
    return pd.concat(dfs, ignore_index=True)

iot = load_folder(IOT_PATH, "iot")
net = load_folder(NETWORK_PATH, "network")
osd = load_folder(OS_PATH, "os")

data = pd.concat([iot, net, osd], ignore_index=True)
data.drop_duplicates(inplace=True)

# ======================================================
# 2. MULTICLASS LABEL SELECTION
# ======================================================
label_col = None
for col in POSSIBLE_LABEL_COLUMNS:
    if col in data.columns:
        if data[col].dropna().astype(str).nunique() > 2:
            label_col = col
            break

if label_col is None:
    if "label" in data.columns:
        label_col = "label"
        print("⚠️ Falling back to binary label.")
    else:
        raise ValueError("No suitable label column found.")

print("Using label column:", label_col)

data = data.dropna(subset=[label_col])

le = LabelEncoder()
data["label_enc"] = le.fit_transform(data[label_col].astype(str))

print("Detected Classes:", le.classes_)
print("Class Distribution:\n", data["label_enc"].value_counts())

# ======================================================
# 3. FEATURE CLEANING
# ======================================================
leak_cols = [c for c in data.columns if "label" in c.lower() or "attack" in c.lower() or "class" in c.lower()]

X = data.select_dtypes(include=["number"]).drop(columns=leak_cols, errors="ignore")
y = data["label_enc"]

imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()
X = scaler.fit_transform(imputer.fit_transform(X))

smote = SMOTE(random_state=42)
X, y = smote.fit_resample(X, y)

X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.25, random_state=42)

# ======================================================
# 4. PYTORCH DATASET
# ======================================================
class IDSData(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y.values, dtype=torch.long)

    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

train_loader = DataLoader(IDSData(X_train, y_train), batch_size=256, shuffle=True)
test_loader  = DataLoader(IDSData(X_test,  y_test),  batch_size=256)

INPUT_DIM = X.shape[1]
NUM_CLASSES = len(le.classes_)

# ======================================================
# 5. MODEL
# ======================================================
class NetworkEncoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )
    def forward(self, x): return self.fc(x)

class HostEncoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )
    def forward(self, x): return self.fc(x)

class TelemetryEncoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )
    def forward(self, x): return self.fc(x)

class CrossModalAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.scale = dim ** -0.5

    def forward(self, q, k, v):
        Q = self.q(q).unsqueeze(1)
        K = self.k(k).unsqueeze(1)
        V = self.v(v).unsqueeze(1)
        scores = torch.bmm(Q, K.transpose(1,2)) * self.scale
        weights = torch.softmax(scores, dim=-1)
        out = torch.bmm(weights, V)
        return out.squeeze(1)

class TemporalAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        w = self.attn(x).softmax(dim=0)
        return x * w

class IDSModel(nn.Module):
    def __init__(self, dim, num_classes):
        super().__init__()
        self.net_enc  = NetworkEncoder(dim)
        self.host_enc = HostEncoder(dim)
        self.iot_enc  = TelemetryEncoder(dim)

        self.cross_attn = CrossModalAttention(128)

        self.fusion = nn.Sequential(
            nn.Linear(128 * 3, 256),
            nn.ReLU()
        )

        self.temporal = TemporalAttention(256)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        e1 = self.net_enc(x)
        e2 = self.host_enc(x)
        e3 = self.iot_enc(x)

        a1 = self.cross_attn(e1, e2, e2)
        a2 = self.cross_attn(e2, e3, e3)
        a3 = self.cross_attn(e3, e1, e1)

        z = self.fusion(torch.cat([a1, a2, a3], dim=1))
        z = self.temporal(z)

        return self.classifier(z)


class TemporalAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Sequential(nn.Linear(dim, 64), nn.Tanh(), nn.Linear(64, 1))
    def forward(self, x): return x * self.attn(x).softmax(dim=0)

class IDSModel(nn.Module):
    def __init__(self, dim, num_classes):
        super().__init__()
        self.net_enc, self.host_enc, self.iot_enc = NetworkEncoder(dim), HostEncoder(dim), TelemetryEncoder(dim)
        self.cross_attn = CrossModalAttention(128)
        self.fusion = nn.Sequential(nn.Linear(128*3, 256), nn.ReLU())
        self.temporal = TemporalAttention(256)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        e1, e2, e3 = self.net_enc(x), self.host_enc(x), self.iot_enc(x)
        a1 = self.cross_attn(e1, e2, e2)
        a2 = self.cross_attn(e2, e3, e3)
        a3 = self.cross_attn(e3, e1, e1)
        z = self.temporal(self.fusion(torch.cat([a1,a2,a3], dim=1)))
        return self.classifier(z)

model = IDSModel(INPUT_DIM, NUM_CLASSES).to(DEVICE)

# ======================================================
# 6. TRAINING (50 EPOCHS + EARLY STOPPING)
# ======================================================
optimizer = optim.Adam(model.parameters(), lr=0.002)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', factor=0.5, patience=4, verbose=True
)

class_weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32).to(DEVICE))

train_losses, train_accs, val_accs = [], [], []
best_val_acc, patience, patience_counter = 0, 7, 0

print("\nTraining model...")
for epoch in range(100):
    model.train()
    correct, total, epoch_loss = 0, 0, 0

    for Xb, yb in train_loader:
        Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        preds = model(Xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        correct += (torch.argmax(preds, dim=1) == yb).sum().item()
        total += yb.size(0)

    train_acc = correct / total
    train_losses.append(epoch_loss / len(train_loader))
    train_accs.append(train_acc)

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for Xb, yb in test_loader:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
            preds = model(Xb)
            correct += (torch.argmax(preds, dim=1) == yb).sum().item()
            total += yb.size(0)

    val_acc = correct / total
    scheduler.step(val_acc)

    val_accs.append(val_acc)

    print(f"Epoch {epoch+1:02d} | Loss: {train_losses[-1]:.4f} | "
          f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        patience_counter = 0
        best_model_state = model.state_dict()
    else:
        patience_counter += 1

    if patience_counter >= patience:
        print(f"Early stopping triggered at epoch {epoch+1}")
        break

model.load_state_dict(best_model_state)

# ======================================================
# 7. FINAL EVALUATION
# ======================================================
model.eval()
all_preds, all_true, all_probs = [], [], []

with torch.no_grad():
    for Xb, yb in test_loader:
        logits = model(Xb.to(DEVICE))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)
        all_preds.extend(preds)
        all_true.extend(yb.numpy())
        all_probs.extend(probs)

acc = accuracy_score(all_true, all_preds)
print("\nAccuracy:", acc)
print("\nClassification Report:\n", classification_report(all_true, all_preds, target_names=le.classes_))
cm = confusion_matrix(all_true, all_preds)
print("\nConfusion Matrix:\n", cm)



# ======================================================
# 8. PLOTS
# ======================================================
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(train_losses, label="Train Loss")
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1,2,2)
plt.plot(train_accs, label="Train Acc")
plt.plot(val_accs, label="Val Acc")
plt.title("Accuracy Curves")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

plt.figure(figsize=(10,7))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=le.classes_,
            yticklabels=le.classes_)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# After evaluation loop
all_probs = np.array(all_probs)
all_true = np.array(all_true)

# ROC
y_bin = label_binarize(all_true, classes=np.arange(NUM_CLASSES))

for i, cls in enumerate(le.classes_):
    fpr, tpr, _ = roc_curve(y_bin[:, i], all_probs[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{cls} (AUC={roc_auc:.2f})")

plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves per Class")
plt.legend(loc="lower right")
plt.show()

# ======================================================
# 10. PRECISION–RECALL CURVES PER CLASS
# ======================================================
plt.figure(figsize=(10, 8))
for i, cls in enumerate(le.classes_):
    precision, recall, _ = precision_recall_curve(y_bin[:, i], all_probs[:, i])
    ap = average_precision_score(y_bin[:, i], all_probs[:, i])
    plt.plot(recall, precision, label=f"{cls} (AP={ap:.2f})")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision–Recall Curves per Class")
plt.legend(loc="lower left")
plt.show()

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# ======================================================
# 11. SHAP EXPLAINABILITY
# ======================================================
print("\nRunning SHAP explainability...")

class ShapWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
    def forward(self, x):
        return self.model(x)

background = torch.tensor(X_train[:100], dtype=torch.float32).to(DEVICE)
test_sample = torch.tensor(X_test[:50], dtype=torch.float32).to(DEVICE)

explainer = shap.GradientExplainer(model, background)
shap_values = explainer.shap_values(test_sample)


sample_idx = 0
pred_class = np.argmax(all_probs[sample_idx])

sv = shap_values[sample_idx, :, pred_class]
features = test_sample[sample_idx].cpu().numpy()

print("SV shape:", sv.shape)
print("Feature shape:", features.shape)

shap.force_plot(
    base_value=0,
    shap_values=sv,
    features=features,
    matplotlib=True
)
