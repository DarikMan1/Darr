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
import pennylane as qml
import numpy as np
from torchvision import datasets, transforms
import uuid
import time
import training_tracker as tracker

# Configuration
N_QUBITS    = 4   # Fewer qubits for faster binary classification
EPOCHS      = 10
MAX_BATCHES = 40  # Limit batches per epoch so quantum training finishes in reasonable time
CATDOG_QCNN_SAVE_PATH = 'models/best_catdog_qcnn.pth'
os.makedirs('models', exist_ok=True)


class CatDogQLayer(nn.Module):
    """Quantum layer for binary cat/dog classification."""
    def __init__(self, n_qubits):
        super(CatDogQLayer, self).__init__()
        self.n_qubits = n_qubits
        self.dev = qml.device('default.qubit', wires=n_qubits)

        @qml.qnode(self.dev, interface='torch')
        def _circuit(inputs, weights1, weights2):
            for i in range(n_qubits):
                qml.RY(inputs[..., i], wires=i)
            for i in range(n_qubits):
                qml.Rot(*weights1[i], wires=i)
            for i in range(0, n_qubits - 1, 2):
                qml.CNOT(wires=[i, i + 1])
            for i in range(n_qubits):
                qml.Rot(*weights2[i], wires=i)
            if n_qubits > 1:
                qml.CNOT(wires=[0, n_qubits - 1])
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        self.qnode   = _circuit
        self.weights1 = nn.Parameter(torch.randn(n_qubits, 3) * 0.1)
        self.weights2 = nn.Parameter(torch.randn(n_qubits, 3) * 0.1)

    def forward(self, x):
        q_out = self.qnode(x, self.weights1, self.weights2)
        return torch.stack(q_out).t() if isinstance(q_out, (list, tuple)) else q_out


class HybridCatDogQCNN(nn.Module):
    """Hybrid Quantum-Classical CNN for Cat vs Dog binary classification."""
    def __init__(self, n_qubits=N_QUBITS):
        super(HybridCatDogQCNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # → 32×32
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # → 16×16
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # →  8×8
        )
        self.pca        = nn.Linear(32 * 8 * 8, n_qubits)
        self.qlayer     = CatDogQLayer(n_qubits)
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(n_qubits),
            nn.Linear(n_qubits, 16), nn.ReLU(),
            nn.Linear(16, 2),
        )

    def forward(self, x):
        x = self.conv(x).view(x.size(0), -1)
        x = torch.sigmoid(self.pca(x)) * 2 * np.pi
        x = self.qlayer(x).to(torch.float32)
        return self.classifier(x)


def train_catdog_qcnn(train_size=1000, is_lab=False):
    """
    Trains the Hybrid QCNN on Cat/Dog dataset.
    Uses CIFAR-10 cats (class 3) and dogs (class 5) as a reliable proxy.
    Progress is reported to training_tracker every batch.
    """
    TRACKER_KEY = 'CatDog_QCNN'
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
        train_loader = DataLoader(subset, batch_size=16, shuffle=True)
        print(f"Loaded {subset_size} Cat/Dog samples from CIFAR-10.")
    except Exception as e:
        print(f"Dataset load failed: {e}. Using synthetic data for demo.")
        X = torch.randn(min(train_size, 300), 3, 64, 64)
        y = torch.randint(0, 2, (min(train_size, 300),))
        from torch.utils.data import TensorDataset
        train_loader = DataLoader(TensorDataset(X, y), batch_size=16, shuffle=True)

    model     = HybridCatDogQCNN(n_qubits=N_QUBITS).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    batches_per_epoch = min(MAX_BATCHES, len(train_loader))
    tracker.start_training(TRACKER_KEY, total_epochs=EPOCHS, total_batches=batches_per_epoch)

    best_acc  = 0
    best_loss = 0
    print("Starting CatDog QCNN Training...")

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

            acc   = 100. * correct / total if total > 0 else 0
            speed = data.size(0) / batch_time   # samples / sec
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
                lab_path = f"models/lab_catdog_qcnn_{uuid.uuid4()}.pth"
                torch.save(model.state_dict(), lab_path)
                CatDogModelRegistry.objects.create(
                    model_type="QCNN", accuracy=acc, train_size=train_size,
                    loss=avg_loss, path=lab_path, is_lab=True
                )
                os.remove(lab_path)
            else:
                torch.save(model.state_dict(), CATDOG_QCNN_SAVE_PATH)
                CatDogModelRegistry.objects.create(
                    model_type="QCNN", accuracy=acc, train_size=train_size,
                    loss=avg_loss, path=CATDOG_QCNN_SAVE_PATH, is_lab=False
                )

    tracker.finish_training(TRACKER_KEY, best_acc, best_loss)
    print(f"CatDog QCNN Training Finished. Best Accuracy: {best_acc:.2f}%")


if __name__ == "__main__":
    train_catdog_qcnn()
