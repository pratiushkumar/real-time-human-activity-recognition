import os
import numpy as np
import torch
from torch.utils.data import Dataset

# 0 = Static, 1 = Dynamic
POSTURE_MAP = {
    1: 1,  # WALKING
    2: 1,  # WALKING_UPSTAIRS
    3: 1,  # WALKING_DOWNSTAIRS
    4: 0,  # SITTING
    5: 0,  # STANDING
    6: 0   # LAYING
}

class HARMotionDataset(Dataset):
    def __init__(self, base_path, split="train"):
        """
        base_path: path to 'UCI HAR Dataset'
        split: 'train' or 'test'
        """
        assert split in ["train", "test"]

        self.split = split
        self.signal_path = os.path.join(
            base_path, split, "Inertial Signals"
        )

        # Load inertial signals
        self.acc_x = np.loadtxt(f"{self.signal_path}/body_acc_x_{split}.txt")
        self.acc_y = np.loadtxt(f"{self.signal_path}/body_acc_y_{split}.txt")
        self.acc_z = np.loadtxt(f"{self.signal_path}/body_acc_z_{split}.txt")

        self.gyro_x = np.loadtxt(f"{self.signal_path}/body_gyro_x_{split}.txt")
        self.gyro_y = np.loadtxt(f"{self.signal_path}/body_gyro_y_{split}.txt")
        self.gyro_z = np.loadtxt(f"{self.signal_path}/body_gyro_z_{split}.txt")

        # Load labels and subjects
        self.activities = np.loadtxt(
            os.path.join(base_path, split, f"y_{split}.txt")
        ).astype(int)

        self.subjects = np.loadtxt(
            os.path.join(base_path, split, f"subject_{split}.txt")
        ).astype(int)

        # Pre-compute posture labels
        self.postures = np.array(
            [POSTURE_MAP[a] for a in self.activities]
        )

        # Pre-compute transition labels
        self.transitions = self._compute_transitions()

    def _compute_transitions(self):
        """
        Transition = 1 if activity changes from previous window
        (within same subject), else 0
        """
        transitions = np.zeros(len(self.activities), dtype=int)

        for i in range(1, len(self.activities)):
            if (
                self.subjects[i] == self.subjects[i - 1]
                and self.activities[i] != self.activities[i - 1]
            ):
                transitions[i] = 1

        return transitions

    def __len__(self):
        return len(self.activities)

    def __getitem__(self, idx):
        # Stack signals → (128, 6)
        sample = np.stack(
            [
                self.acc_x[idx],
                self.acc_y[idx],
                self.acc_z[idx],
                self.gyro_x[idx],
                self.gyro_y[idx],
                self.gyro_z[idx],
            ],
            axis=1,
        )

        X = torch.tensor(sample, dtype=torch.float32)

        # Labels (convert to zero-based where needed)
        y_activity = torch.tensor(self.activities[idx] - 1, dtype=torch.long)
        y_posture = torch.tensor(self.postures[idx], dtype=torch.long)
        y_transition = torch.tensor(self.transitions[idx], dtype=torch.float32)

        return X, y_activity, y_posture, y_transition
    
class HARMotionSequenceDataset(Dataset):
    def __init__(self, base_path, split="train", seq_len=5):
        """
        Dataset for CNN + LSTM.
        Returns sequences of windows while respecting subject boundaries.

        Each item returns:
        X_seq   -> (seq_len, 128, 6)
        y_act   -> activity label of LAST window
        y_pos   -> posture label of LAST window
        y_trans -> transition label of LAST window
        """
        assert split in ["train", "test"]

        self.seq_len = seq_len
        self.base_dataset = HARMotionDataset(base_path, split)

        self.activities = self.base_dataset.activities
        self.subjects = self.base_dataset.subjects

        # Pre-compute valid sequence end indices
        self.valid_indices = self._build_valid_indices()

    def _build_valid_indices(self):
        """
        A valid index i means:
        - i >= seq_len - 1
        - All windows from [i-seq_len+1 ... i] belong to the same subject
        """
        valid = []
        for i in range(len(self.activities)):
            if i < self.seq_len - 1:
                continue

            subject_block = self.subjects[i - self.seq_len + 1 : i + 1]
            if len(set(subject_block)) == 1:
                valid.append(i)

        return valid

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        end_idx = self.valid_indices[idx]
        start_idx = end_idx - self.seq_len + 1

        # Build sequence of windows
        X_seq = []
        for i in range(start_idx, end_idx + 1):
            X, _, _, _ = self.base_dataset[i]
            X_seq.append(X)

        X_seq = torch.stack(X_seq)  # (seq_len, 128, 6)

        # Labels from the LAST window only
        _, y_act, y_pos, y_trans = self.base_dataset[end_idx]

        return X_seq, y_act, y_pos, y_trans