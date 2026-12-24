from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import CNN

HERE = Path(__file__).parent
EPOCHS = 5


#loss and Adam
def main():
    normalize = transforms.Normalize((0.1307,), (0.3081,))
    # Small random rotations, shifts and resizing, so that the model
    # copes better with hand-drawn digits
    train_transform = transforms.Compose([
        transforms.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        normalize,
    ])
    test_transform = transforms.Compose([transforms.ToTensor(), normalize])

    train_data = datasets.MNIST(HERE / "data", train=True, download=True, transform=train_transform)
    test_data = datasets.MNIST(HERE / "data", train=False, download=True, transform=test_transform)
    train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=1000)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    model = CNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        model.train()
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            if i % 100 == 0:
                print(f"Epoch {epoch+1}, batch {i}/{len(train_loader)}, loss {loss.item():.4f}")

        model.eval()
        correct = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                correct += (model(images).argmax(1) == labels).sum().item()
        print(f"Epoch {epoch+1}: accuracy = {100 * correct / len(test_data):.2f}%")

    torch.save(model.state_dict(), HERE / "mnist_cnn.pth")
    print("Model saved to mnist_cnn.pth")


if __name__ == "__main__":
    main()
