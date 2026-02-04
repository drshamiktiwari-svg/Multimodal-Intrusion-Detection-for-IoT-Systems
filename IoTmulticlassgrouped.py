# -*- coding: utf-8 -*-
"""
Multiclass IDS Multimodal Model (Grouped Classes)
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

# ======================================================
# 1. LOAD & MERGE TON_IoT DATA
# ======================================================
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
# 2. LABEL SELECTION + GROUPING
# ======================================================
label_col = None
for col in POSSIBLE_LABEL_COLUMNS:
    if col in data.columns:
        label_col = col
        break

if label_col is None:
    raise ValueError("No suitable label column found.")

print("Using label column:", label_col)

data = data.dropna(subset=[label_col])
data[label_col] = data[label_col].astype(str).str.lower()

# ---------- CLASS GROUP MAP ----------
GROUP_MAP = {
    "normal": "normal",

    "dos": "dos_ddos",
    "ddos": "dos_ddos",

    "scanning": "web_attack",
    "xss": "web_attack",
    "injection": "web_attack",
    "password": "web_attack",

    "ransomware": "malware",
    "backdoor": "malware",
    "mitm": "malware"
}

data["label_grouped"] = data[label_col].map(GROUP_MAP)
data["label_grouped"].fillna("malware", inplace=True)

print("\nGrouped Distribution:\n", data["label_grouped"].value_counts())

le = LabelEncoder()
data["label_enc"] = le.fit_transform(data["label_grouped"])

print("\nFinal Classes:", le.classes_)

# ======================================================
# 3. FEATURE CLEANING
# ======================================================
leak_cols = [c for c in data.columns if "label" in c.lower() or "attack" in c.lower() or "class" in c.lower()]

X = data.select_dtypes(include=["number"]).drop(columns=leak_cols, errors="ignore")
y = data["label_enc"]

X = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X))
X, y = SMOTE(random_state=42).fit_resample(X, y)

X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.25, random_state=42)

# ======================================================
# 4. DATASET
# ======================================================
class IDSData(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y.values if hasattr(y, "values") else y, dtype=torch.long)
    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

train_loader = DataLoader(IDSData(X_train, y_train), batch_size=256, shuffle=True)
test_loader  = DataLoader(IDSData(X_test, y_test),  batch_size=256)

INPUT_DIM = X.shape[1]
NUM_CLASSES = len(le.classes_)

# ======================================================
# 5. MODEL (UNCHANGED)
# ======================================================
class Encoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(dim,256), nn.ReLU(), nn.Linear(256,128))
    def forward(self,x): return self.fc(x)

class CrossModalAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.q,self.k,self.v = nn.Linear(dim,dim), nn.Linear(dim,dim), nn.Linear(dim,dim)
        self.scale = dim**-0.5
    def forward(self,q,k,v):
        Q,K,V = self.q(q).unsqueeze(1), self.k(k).unsqueeze(1), self.v(v).unsqueeze(1)
        w = torch.softmax(torch.bmm(Q,K.transpose(1,2))*self.scale, dim=-1)
        return torch.bmm(w,V).squeeze(1)

class TemporalAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Sequential(nn.Linear(dim,64), nn.Tanh(), nn.Linear(64,1))
    def forward(self,x): return x * self.attn(x).softmax(dim=0)

class IDSModel(nn.Module):
    def __init__(self, dim, num_classes):
        super().__init__()
        self.e1,self.e2,self.e3 = Encoder(dim),Encoder(dim),Encoder(dim)
        self.cross = CrossModalAttention(128)
        self.fusion = nn.Sequential(nn.Linear(128*3,256), nn.ReLU())
        self.temp = TemporalAttention(256)
        self.cls = nn.Linear(256,num_classes)
    def forward(self,x):
        a,b,c = self.e1(x),self.e2(x),self.e3(x)
        z = self.temp(self.fusion(torch.cat([
            self.cross(a,b,b),
            self.cross(b,c,c),
            self.cross(c,a,a)],1)))
        return self.cls(z)

model = IDSModel(INPUT_DIM, NUM_CLASSES).to(DEVICE)

# ======================================================
# 6. TRAINING (UNCHANGED)
# ======================================================
optimizer = optim.Adam(model.parameters(), lr=0.002)
class_weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights,dtype=torch.float32).to(DEVICE))

for epoch in range(100):
    model.train()
    for Xb,yb in train_loader:
        Xb,yb=Xb.to(DEVICE),yb.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(Xb), yb)
        loss.backward()
        optimizer.step()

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
# 8. TRAINING CURVES
# ======================================================
plt.figure(figsize=(10,7))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=le.classes_,
            yticklabels=le.classes_)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ======================================================
# 9. ROC CURVES
# ======================================================
all_probs = np.array(all_probs)
all_true = np.array(all_true)

y_bin = label_binarize(all_true, classes=np.arange(NUM_CLASSES))

plt.figure(figsize=(10,8))
for i, cls in enumerate(le.classes_):
    fpr, tpr, _ = roc_curve(y_bin[:, i], all_probs[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2.5, label=f"{cls} (AUC={roc_auc:.2f})")

plt.plot([0,1],[0,1],'k--')
plt.title("ROC Curves (Grouped Classes)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# ======================================================
# 10. PRECISION–RECALL CURVES
# ======================================================
plt.figure(figsize=(10,8))
for i, cls in enumerate(le.classes_):
    precision, recall, _ = precision_recall_curve(y_bin[:, i], all_probs[:, i])
    ap = average_precision_score(y_bin[:, i], all_probs[:, i])
    plt.plot(recall, precision, lw=2.5, label=f"{cls} (AP={ap:.2f})")

plt.title("Precision–Recall Curves (Grouped Classes)")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# ======================================================
# 11. SHAP EXPLAINABILITY
# ======================================================
print("\nRunning SHAP...")

background = torch.tensor(X_train[:100], dtype=torch.float32).to(DEVICE)
test_sample = torch.tensor(X_test[:50], dtype=torch.float32).to(DEVICE)

explainer = shap.GradientExplainer(model, background)
shap_values = explainer.shap_values(test_sample)

sample_idx = 0
pred_class = np.argmax(all_probs[sample_idx])

sv = shap_values[sample_idx, :, pred_class]
features = test_sample[sample_idx].cpu().numpy()

shap.force_plot(
    base_value=0,
    shap_values=sv,
    features=features,
    matplotlib=True
)
