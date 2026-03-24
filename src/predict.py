import torch
import numpy as np

from model import CNNLSTMMultiTaskModel
from dataset import HARMotionSequenceDataset

# ===================== CONFIG =====================
MODEL_PATH = "model_lstm.pth"
SEQ_LEN = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BASE_PATH = "/Users/anshulsingh/Downloads/UCI HAR Dataset"

# ===================== LABEL MAPS =====================
ACTIVITY_MAP = {
    0: "WALKING",
    1: "WALKING_UPSTAIRS",
    2: "WALKING_DOWNSTAIRS",
    3: "SITTING",
    4: "STANDING",
    5: "LAYING",
}

POSTURE_MAP = {
    0: "Static",
    1: "Dynamic",
}

# ===================== LOAD MODEL =====================
def load_model():
    model = CNNLSTMMultiTaskModel().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model


# ===================== PREDICTION FUNCTION =====================
def predict(sequence):
    """
    sequence: numpy array of shape (seq_len, 128, 6)
    """
    assert sequence.shape == (SEQ_LEN, 128, 6), \
        f"Expected shape {(SEQ_LEN, 128, 6)}, got {sequence.shape}"

    model = load_model()

    X = torch.tensor(sequence, dtype=torch.float32)
    X = X.unsqueeze(0).to(DEVICE)  # (1, seq_len, 128, 6)

    with torch.no_grad():
        act_out, pos_out, trans_out = model(X)

        act_prob = torch.softmax(act_out, dim=1)
        pos_prob = torch.softmax(pos_out, dim=1)
        trans_prob = torch.sigmoid(trans_out)

        act_idx = torch.argmax(act_prob, dim=1).item()
        pos_idx = torch.argmax(pos_prob, dim=1).item()
        trans_flag = trans_prob.item() > 0.5

    return {
        "activity": ACTIVITY_MAP[act_idx],
        "activity_confidence": act_prob[0, act_idx].item(),
        "posture": POSTURE_MAP[pos_idx],
        "posture_confidence": pos_prob[0, pos_idx].item(),
        "transition_detected": trans_flag,
        "transition_confidence": trans_prob.item(),
    }


# ===================== REAL DATA DEMO =====================
def demo_with_real_data():
    print("\n================ REAL DATA DEMO ================\n")

    seq_dataset = HARMotionSequenceDataset(
        BASE_PATH, split="test", seq_len=SEQ_LEN
    )

    # Take ONE real sequence
    X_seq, y_act, y_pos, y_trans = seq_dataset[0]

    result = predict(X_seq.numpy())

    print("Model Prediction")
    print("-------------------")
    print(f"Activity   : {result['activity']} "
          f"(confidence={result['activity_confidence']:.2f})")
    print(f"Posture    : {result['posture']} "
          f"(confidence={result['posture_confidence']:.2f})")
    print(f"Transition : {'YES' if result['transition_detected'] else 'NO'} "
          f"(confidence={result['transition_confidence']:.2f})")

    print("\nGround Truth (Last Window)")
    print("----------------------------")
    print(f"Activity Label   : {ACTIVITY_MAP[y_act.item()]}")
    print(f"Posture Label    : {POSTURE_MAP[y_pos.item()]}")
    print(f"Transition Label : {int(y_trans.item())}")


# ===================== MAIN =====================
if __name__ == "__main__":
    print("\n============= HAR CNN + LSTM SYSTEM =============\n")

    # ---------- Dummy Demo ----------
    print("Running DUMMY input demo...\n")

    dummy_sequence = np.random.randn(SEQ_LEN, 128, 6)
    dummy_result = predict(dummy_sequence)

    print("Dummy Prediction")
    print("------------------")
    print(f"Activity   : {dummy_result['activity']} "
          f"(confidence={dummy_result['activity_confidence']:.2f})")
    print(f"Posture    : {dummy_result['posture']} "
          f"(confidence={dummy_result['posture_confidence']:.2f})")
    print(f"Transition : {'YES' if dummy_result['transition_detected'] else 'NO'} "
          f"(confidence={dummy_result['transition_confidence']:.2f})")

    # ---------- Real Data Demo ----------
    demo_with_real_data()