# -*- coding: utf-8 -*-
"""
Binary IDS Multimodal Model (No Grouping)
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
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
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
# 1. LOAD DATA
# ======================================================
BASE_PATH = r"C:\datasetiot"
IOT_PATH = os.path.join(BASE_PATH, "iot")
NETWORK_PATH = os.path.join(BASE_PATH, "network")
OS_PATH = os.path.join(BASE_PATH, "os")

POSSIBLE_LABEL_COLUMNS = ["attack_type", "type", "Attack", "Class", "label"]

def load_folder(folder_path, source_name):
    dfs = []
    for file in os.listdir(folder_path):
        if file.endswith(".csv"):
            path = os.path.join(folder_path, file)
            df = pd.read_csv(path, low_memory=False)
            df["data_source"] = source_name
            dfs.append(df)
            print(f"Loaded: {file} | {df.shape}")
    return pd.concat(dfs, ignore_index=True)

iot = load_folder(IOT_PATH, "iot")
net = load_folder(NETWORK_PATH, "network")
osd = load_folder(OS_PATH, "os")

data = pd.concat([iot, net, osd], ignore_index=True).drop_duplicates()

# ======================================================
# 2. BINARY LABEL
# ======================================================
label_col = next((c for c in POSSIBLE_LABEL_COLUMNS if c in data.columns), None)
if label_col is None:
    raise ValueError("No suitable label column found.")

data[label_col] = data[label_col].astype(str).str.lower()
data["label_enc"] = data[label_col].apply(lambda x: 0 if "normal" in x else 1)
print("Binary Distribution:\n", data["label_enc"].value_counts())

# ======================================================
# 3. FEATURES
# ======================================================
leak_cols = [c for c in data.columns if "label" in c.lower() or "attack" in c.lower()]
X = data.select_dtypes(include=["number"]).drop(columns=leak_cols, errors="ignore")
y = data["label_enc"]

X = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X))
X, y = SMOTE(random_state=42).fit_resample(X, y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.25, random_state=42
)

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
test_loader  = DataLoader(IDSData(X_test, y_test), batch_size=256)

INPUT_DIM = X.shape[1]

# ======================================================
# 5. MODEL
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
    def __init__(self, dim):
        super().__init__()
        self.e1,self.e2,self.e3 = Encoder(dim),Encoder(dim),Encoder(dim)
        self.cross = CrossModalAttention(128)
        self.fusion = nn.Sequential(nn.Linear(128*3,256), nn.ReLU())
        self.temp = TemporalAttention(256)
        self.cls = nn.Linear(256,2)
    def forward(self,x):
        a,b,c = self.e1(x),self.e2(x),self.e3(x)
        z = self.temp(self.fusion(torch.cat([
            self.cross(a,b,b),
            self.cross(b,c,c),
            self.cross(c,a,a)],1)))
        return self.cls(z)

model = IDSModel(INPUT_DIM).to(DEVICE)

# ======================================================
# 6. TRAIN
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
# 7. EVALUATION
# ======================================================
model.eval()
all_probs,all_preds,all_true=[],[],[]
with torch.no_grad():
    for Xb,yb in test_loader:
        logits=model(Xb.to(DEVICE))
        probs=torch.softmax(logits,1).cpu().numpy()
        all_probs.extend(probs)
        all_preds.extend(np.argmax(probs,1))
        all_true.extend(yb.numpy())

all_probs=np.array(all_probs)
probs_pos=all_probs[:,1]

print("Accuracy:", accuracy_score(all_true,all_preds))
print(classification_report(all_true,all_preds))

cm=confusion_matrix(all_true,all_preds)
sns.heatmap(cm,annot=True,fmt="d",cmap="Blues")
plt.title("Confusion Matrix")
plt.show()

# ======================================================
# 8. IMPROVED ROC
# ======================================================
fpr,tpr,_=roc_curve(all_true,probs_pos)
roc_auc=auc(fpr,tpr)

plt.figure(figsize=(8,6))
plt.plot(fpr,tpr,lw=3,label=f"AUC={roc_auc:.2f}")
plt.plot([0,1],[0,1],'k--')
plt.title("ROC Curve",fontsize=16)
plt.xlabel("FPR"); plt.ylabel("TPR")
plt.grid(alpha=0.3)
plt.legend()
plt.show()

# ======================================================
# 9. IMPROVED PR
# ======================================================
precision,recall,_=precision_recall_curve(all_true,probs_pos)
ap=average_precision_score(all_true,probs_pos)

plt.figure(figsize=(8,6))
plt.plot(recall,precision,lw=3,label=f"AP={ap:.2f}",color="green")
plt.title("Precision-Recall Curve",fontsize=16)
plt.xlabel("Recall"); plt.ylabel("Precision")
plt.grid(alpha=0.3)
plt.legend()
plt.show()

# ======================================================
# 10. SHAP
# ======================================================
background=torch.tensor(X_train[:100],dtype=torch.float32).to(DEVICE)
test_sample=torch.tensor(X_test[:50],dtype=torch.float32).to(DEVICE)

explainer=shap.GradientExplainer(model,background)
shap_values=explainer.shap_values(test_sample)

sample_idx=0
features=np.squeeze(test_sample[sample_idx].cpu().numpy()).reshape(-1)

sv = shap_values[1][sample_idx] if isinstance(shap_values,list) else shap_values[sample_idx]
sv = np.squeeze(np.array(sv)).reshape(-1)

min_len=min(len(features),len(sv))
features,sv=features[:min_len],sv[:min_len]

shap.force_plot(0,sv,features,matplotlib=True)
