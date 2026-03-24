import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

from dataset import HARMotionDataset
from model import CNNMultiTaskModel

# ---------------- Config ----------------
BASE_PATH = "/Users/anshulsingh/Downloads/UCI HAR Dataset"
BATCH_SIZE = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- Load Data ----------------
test_dataset = HARMotionDataset(BASE_PATH, split="test")
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ---------------- Load Model ----------------
model = CNNMultiTaskModel().to(DEVICE)
model.load_state_dict(torch.load("model.pth", map_location=DEVICE))
model.eval()

# ---------------- Containers ----------------
all_act_preds, all_act_true = [], []
all_pos_preds, all_pos_true = [], []
all_trans_preds, all_trans_true = [], []

# ---------------- Evaluation Loop ----------------
with torch.no_grad():
    for X, y_act, y_pos, y_trans in test_loader:
        X = X.to(DEVICE)

        act_out, pos_out, trans_out = model(X)

        act_pred = torch.argmax(act_out, dim=1).cpu().numpy()
        pos_pred = torch.argmax(pos_out, dim=1).cpu().numpy()
        trans_pred = (torch.sigmoid(trans_out).squeeze() > 0.5).cpu().numpy()

        all_act_preds.extend(act_pred)
        all_act_true.extend(y_act.numpy())

        all_pos_preds.extend(pos_pred)
        all_pos_true.extend(y_pos.numpy())

        all_trans_preds.extend(trans_pred)
        all_trans_true.extend(y_trans.numpy())

# ---------------- Metrics ----------------
print("Activity Accuracy:", accuracy_score(all_act_true, all_act_preds))
print("Posture Accuracy:", accuracy_score(all_pos_true, all_pos_preds))
print("Transition F1:", f1_score(all_trans_true, all_trans_preds))