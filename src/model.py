import torch
import torch.nn as nn
import torch.nn.functional as F

class CNNMultiTaskModel(nn.Module):
    def __init__(self):
        super(CNNMultiTaskModel, self).__init__()

        # -------- Shared CNN Backbone --------
        self.conv1 = nn.Conv1d(
            in_channels=6, out_channels=64, kernel_size=5, padding=2
        )
        self.conv2 = nn.Conv1d(
            in_channels=64, out_channels=128, kernel_size=5, padding=2
        )

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)

        # Global pooling → fixed-size representation
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # -------- Task-specific Heads --------
        self.activity_head = nn.Linear(128, 6)
        self.posture_head = nn.Linear(128, 2)
        self.transition_head = nn.Linear(128, 1)

    def forward(self, x):
        """
        x shape: (batch_size, 128, 6)
        """

        # Convert to (batch, channels, time)
        x = x.permute(0, 2, 1)

        # Shared CNN
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))

        # Global pooling
        x = self.global_pool(x).squeeze(-1)

        # Heads
        activity_out = self.activity_head(x)
        posture_out = self.posture_head(x)
        transition_out = self.transition_head(x)

        return activity_out, posture_out, transition_out


# ---------------------- CNN + LSTM Multi-Task Model ----------------------
class CNNLSTMMultiTaskModel(nn.Module):
    def __init__(self, lstm_hidden_size=128, lstm_layers=1):
        super(CNNLSTMMultiTaskModel, self).__init__()

        # -------- Shared CNN Backbone (same as CNNMultiTaskModel) --------
        self.conv1 = nn.Conv1d(
            in_channels=6, out_channels=64, kernel_size=5, padding=2
        )
        self.conv2 = nn.Conv1d(
            in_channels=64, out_channels=128, kernel_size=5, padding=2
        )

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)

        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # -------- LSTM for temporal modeling --------
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_layers,
            batch_first=True
        )

        # -------- Task-specific Heads --------
        self.activity_head = nn.Linear(lstm_hidden_size, 6)
        self.posture_head = nn.Linear(lstm_hidden_size, 2)
        self.transition_head = nn.Linear(lstm_hidden_size, 1)

    def forward(self, x):
        """
        x shape: (batch_size, seq_len, 128, 6)
        """

        B, T, _, _ = x.shape

        # Merge batch and time for CNN processing
        x = x.view(B * T, 128, 6)
        x = x.permute(0, 2, 1)  # (B*T, 6, 128)

        # -------- CNN Feature Extraction --------
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.global_pool(x).squeeze(-1)  # (B*T, 128)

        # Restore sequence dimension
        x = x.view(B, T, -1)  # (batch_size, seq_len, 128)

        # -------- LSTM --------
        lstm_out, _ = self.lstm(x)

        # Use last time-step output
        final_feat = lstm_out[:, -1, :]

        # -------- Heads --------
        activity_out = self.activity_head(final_feat)
        posture_out = self.posture_head(final_feat)
        transition_out = self.transition_head(final_feat)

        return activity_out, posture_out, transition_out