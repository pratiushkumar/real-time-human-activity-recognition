import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import HARMotionDataset
from model import CNNMultiTaskModel

BASE_PATH = "/Users/anshulsingh/Downloads/UCI HAR Dataset"

BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load Dataset & DataLoader-
train_dataset = HARMotionDataset(BASE_PATH, split="train")
test_dataset  = HARMotionDataset(BASE_PATH, split="test")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# Initialize Model & Losses-
model = CNNMultiTaskModel().to(DEVICE)

activity_criterion = nn.CrossEntropyLoss()
posture_criterion = nn.CrossEntropyLoss()
transition_criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(), lr=LEARNING_RATE
)

# Training Loop-
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for X, y_act, y_pos, y_trans in train_loader:
        X = X.to(DEVICE)
        y_act = y_act.to(DEVICE)
        y_pos = y_pos.to(DEVICE)
        y_trans = y_trans.to(DEVICE)

        optimizer.zero_grad()

        act_out, pos_out, trans_out = model(X)

        loss_act = activity_criterion(act_out, y_act)
        loss_pos = posture_criterion(pos_out, y_pos)
        loss_trans = transition_criterion(
            trans_out.squeeze(), y_trans
        )

        loss = loss_act + loss_pos + 2.0 * loss_trans
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {avg_loss:.4f}")
    # Save trained model
torch.save(model.state_dict(), "model.pth")
print("Model saved as model.pth")