import torch
import torch.nn as nn
import torch.nn.functional as F

#structure

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):                        
        x = self.pool(F.relu(self.conv1(x)))   #feature extraction happens here: two rounds of conv, relU and max pooling 
        x = self.pool(F.relu(self.conv2(x)))    
        x = torch.flatten(x, 1)                  #flattening aka  reshapes the features to a list
        x = F.relu(self.fc1(x))                  #linear layers turns the features into 10 scores
        return self.fc2(x)                       # [B, 10] raw scores