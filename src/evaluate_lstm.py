import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

from dataset import HARMotionSequenceDataset
from model import CNNLSTMMultiTaskModel

# ===================== CONFIG =====================
BASE_PATH = "/Users/anshulsingh/Downloads/UCI HAR Dataset"

SEQ_LEN = 5
BATCH_SIZE = 32

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ===================== DATA =====================
test_dataset = HARMotionSequenceDataset(
    BASE_PATH, split="test", seq_len=SEQ_LEN
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# ===================== MODEL =====================
model = CNNLSTMMultiTaskModel().to(DEVICE)
model.load_state_dict(
    torch.load("model_lstm.pth", map_location=DEVICE)
)
model.eval()

# ===================== CONTAINERS =====================
all_act_preds, all_act_true = [], []
all_pos_preds, all_pos_true = [], []
all_trans_preds, all_trans_true = [], []

# ===================== EVALUATION LOOP =====================
with torch.no_grad():
    for X_seq, y_act, y_pos, y_trans in test_loader:
        X_seq = X_seq.to(DEVICE)

        act_out, pos_out, trans_out = model(X_seq)

        act_pred = torch.argmax(act_out, dim=1).cpu().numpy()
        pos_pred = torch.argmax(pos_out, dim=1).cpu().numpy()
        trans_pred = (torch.sigmoid(trans_out).squeeze() > 0.5).cpu().numpy()

        all_act_preds.extend(act_pred)
        all_act_true.extend(y_act.numpy())

        all_pos_preds.extend(pos_pred)
        all_pos_true.extend(y_pos.numpy())

        all_trans_preds.extend(trans_pred)
        all_trans_true.extend(y_trans.numpy())

# ===================== METRICS =====================
activity_acc = accuracy_score(all_act_true, all_act_preds)
posture_acc = accuracy_score(all_pos_true, all_pos_preds)
transition_f1 = f1_score(all_trans_true, all_trans_preds)

print(f"Activity Accuracy   : {activity_acc:.4f}")
print(f"Posture Accuracy    : {posture_acc:.4f}")
print(f"Transition F1-score : {transition_f1:.4f}")