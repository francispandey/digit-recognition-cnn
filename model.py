import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):                        # [B, 1, 28, 28]
        x = self.pool(F.relu(self.conv1(x)))     # [B, 32, 14, 14]
        x = self.pool(F.relu(self.conv2(x)))     # [B, 64, 7, 7]
        x = torch.flatten(x, 1)                  # [B, 3136]
        x = F.relu(self.fc1(x))
        return self.fc2(x)                       # [B, 10] raw scores