import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, r2_score, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns

# --- STEP 1: LOAD DATA ---
# Using the file you uploaded directly
df = pd.read_csv('METABRIC_RNA_Mutation.csv', low_memory=False)

# --- STEP 2: PREPROCESSING ---
target_col = 'pam50_+_claudin-low_subtype'
survival_col = 'overall_survival_months'

# Remove rows with missing targets
df = df.dropna(subset=[target_col, survival_col])

# Feature Selection: Use all numeric columns (genomic data)
all_numeric = df.select_dtypes(include=[np.number]).columns.tolist()
exclude = [survival_col, 'overall_survival', 'patient_id', 'tumor_stage', 'cohort']
features = [col for col in all_numeric if col not in exclude]

X = df[features].fillna(0).values
le = LabelEncoder()
y_subtype = le.fit_transform(df[target_col])
# Normalize survival to [0,1] range
max_survival = df[survival_col].max()
y_survival = (df[survival_col] / max_survival).values.reshape(-1, 1)

# Split and Scale [cite: 300]
X_train, X_test, y_sub_train, y_sub_test, y_surv_train, y_surv_test = train_test_split(
    X, y_subtype, y_survival, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_t = torch.FloatTensor(scaler.fit_transform(X_train))
X_test_t = torch.FloatTensor(scaler.transform(X_test))
y_sub_train_t = torch.LongTensor(y_sub_train)
y_surv_train_t = torch.FloatTensor(y_surv_train)

# --- STEP 3: DUAL-HEAD ARCHITECTURE ---
class MultiTaskCancerModel(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(MultiTaskCancerModel, self).__init__()
        # Shared Trunk: Suggestion from research to learn common patterns
        self.shared = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128), nn.ReLU()
        )
        # Head 1: Subtype Classification
        self.subtype_head = nn.Linear(128, num_classes)
        # Head 2: Survival Prognosis (Regression)
        self.survival_head = nn.Sequential(nn.Linear(128, 1), nn.Sigmoid())

    def forward(self, x):
        feat = self.shared(x)
        return self.subtype_head(feat), self.survival_head(feat)

# --- STEP 4: TRAINING ---
model = MultiTaskCancerModel(X_train.shape[1], len(le.classes_))
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(101):
    model.train()
    optimizer.zero_grad()
    p_sub, p_surv = model(X_train_t)
    # Combined Loss: Sum of classification and regression errors
    loss = nn.CrossEntropyLoss()(p_sub, y_sub_train_t) + nn.MSELoss()(p_surv, y_surv_train_t)
    loss.backward()
    optimizer.step()
    if epoch % 20 == 0:
        print(f"Epoch {epoch:3d} | Joint Loss: {loss.item():.4f}")

# --- STEP 5: COMPREHENSIVE RESULTS ---
model.eval()
with torch.no_grad():
    sub_logits, surv_preds_t = model(X_test_t)
    _, sub_preds = torch.max(sub_logits, 1)
    surv_preds = surv_preds_t.numpy()

# 1. Subtype Results
print("\n" + "="*30)
print("1. SUBTYPE CLASSIFICATION RESULTS")
print("="*30)
print(classification_report(y_sub_test, sub_preds, target_names=le.classes_))

# 2. Survival Results
print("\n" + "="*30)
print("2. SURVIVAL PROGNOSIS RESULTS")
print("="*30)
mse = mean_squared_error(y_surv_test, surv_preds)
r2 = r2_score(y_surv_test, surv_preds)
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"R-squared (R2) Score:     {r2:.4f}")

# Visualizing Survival Prediction [cite: 304, 611]
plt.figure(figsize=(12, 5))

# Subplot 1: Subtype Confusion Matrix
plt.subplot(1, 2, 1)
sns.heatmap(confusion_matrix(y_sub_test, sub_preds), annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title('Subtype Classification')

# Subplot 2: Survival Actual vs Predicted
plt.subplot(1, 2, 2)
plt.scatter(y_surv_test * max_survival, surv_preds * max_survival, alpha=0.5, color='green')
plt.plot([0, max_survival], [0, max_survival], 'r--')
plt.title('Survival Months: Actual vs Predicted')
plt.xlabel('Actual Months')
plt.ylabel('Predicted Months')

plt.tight_layout()
plt.show()
