import os
import django

if __name__ == "__main__":
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'Backend.settings')
    django.setup()

from application.models import CatDogModelRegistry
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import uuid
import time
from torchvision import datasets, transforms
import training_tracker as tracker

EPOCHS      = 10
MAX_BATCHES = 60   # Limit per epoch
CATDOG_CNN_SAVE_PATH = 'models/best_catdog_cnn.pth'
os.makedirs('models', exist_ok=True)


class CatDogCNN(nn.Module):
    """Classical CNN for binary Cat vs Dog classification."""
    def __init__(self):
        super(CatDogCNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # → 32×32
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # → 16×16
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2), # →  8×8
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),
            nn.Linear(256, 2),  # Cat=0, Dog=1
        )

    def forward(self, x):
        x = self.conv(x).view(x.size(0), -1)
        return self.classifier(x)


def train_catdog_cnn(train_size=2000, is_lab=False):
    """
    Trains the CatDog CNN using CIFAR-10 cats (class 3) and dogs (class 5).
    Progress is reported to training_tracker every batch.
    """
    TRACKER_KEY = 'CatDog_CNN'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    try:
        full_dataset    = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
        cat_dog_indices = [i for i, (_, label) in enumerate(full_dataset) if label in [3, 5]]

        class CatDogSubset(torch.utils.data.Dataset):
            def __init__(self, dataset, indices):
                self.dataset = dataset
                self.indices = indices
            def __len__(self):
                return len(self.indices)
            def __getitem__(self, idx):
                img, label = self.dataset[self.indices[idx]]
                return img, (0 if label == 3 else 1)

        full_catdog  = CatDogSubset(full_dataset, cat_dog_indices)
        subset_size  = min(train_size, len(full_catdog))
        indices      = torch.randperm(len(full_catdog))[:subset_size]
        subset       = torch.utils.data.Subset(full_catdog, indices.tolist())
        train_loader = DataLoader(subset, batch_size=32, shuffle=True)
        print(f"Loaded {subset_size} Cat/Dog samples from CIFAR-10.")
    except Exception as e:
        print(f"Dataset load failed: {e}. Using synthetic data.")
        X = torch.randn(min(train_size, 500), 3, 64, 64)
        y = torch.randint(0, 2, (min(train_size, 500),))
        from torch.utils.data import TensorDataset
        train_loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)

    model     = CatDogCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    batches_per_epoch = min(MAX_BATCHES, len(train_loader))
    tracker.start_training(TRACKER_KEY, total_epochs=EPOCHS, total_batches=batches_per_epoch)

    best_acc  = 0
    best_loss = 0
    print("Starting CatDog CNN Training...")

    for epoch in range(EPOCHS):
        model.train()
        correct      = 0
        total        = 0
        running_loss = 0

        for i, (data, target) in enumerate(train_loader):
            if i >= MAX_BATCHES:
                break
            data, target = data.to(device), target.to(device)

            t_batch = time.time()
            optimizer.zero_grad()
            output = model(data)
            loss   = criterion(output, target)
            loss.backward()
            optimizer.step()
            batch_time = max(time.time() - t_batch, 1e-6)

            running_loss += loss.item()
            pred    = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total   += target.size(0)

            acc      = 100. * correct / total if total > 0 else 0
            speed    = data.size(0) / batch_time
            avg_loss = running_loss / (i + 1)

            # ── Update progress tracker ──────────────────────────────
            tracker.update_batch(
                key=TRACKER_KEY,
                epoch=epoch + 1,
                batch=i + 1,
                loss=avg_loss,
                accuracy=acc,
                speed=speed,
            )

        # End of epoch
        avg_loss = running_loss / max(1, min(MAX_BATCHES, len(train_loader)))
        acc      = 100. * correct / total if total > 0 else 0
        tracker.update_epoch(TRACKER_KEY, epoch + 1, avg_loss, acc)
        print(f"Epoch {epoch+1}: Loss {avg_loss:.4f}, Acc {acc:.2f}%")

        if acc > best_acc:
            best_acc  = acc
            best_loss = avg_loss
            if is_lab:
                lab_path = f"models/lab_catdog_cnn_{uuid.uuid4()}.pth"
                torch.save(model.state_dict(), lab_path)
                CatDogModelRegistry.objects.create(
                    model_type="CNN", accuracy=acc, train_size=train_size,
                    loss=avg_loss, path=lab_path, is_lab=True
                )
                os.remove(lab_path)
            else:
                torch.save(model.state_dict(), CATDOG_CNN_SAVE_PATH)
                CatDogModelRegistry.objects.create(
                    model_type="CNN", accuracy=acc, train_size=train_size,
                    loss=avg_loss, path=CATDOG_CNN_SAVE_PATH, is_lab=False
                )

    tracker.finish_training(TRACKER_KEY, best_acc, best_loss)
    print(f"CatDog CNN Training Finished. Best Accuracy: {best_acc:.2f}%")


if __name__ == "__main__":
    train_catdog_cnn()
