import os
import django

if __name__ == "__main__":
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'Backend.settings')
    django.setup()

from application.models import FaceModelRegistry, RegisteredFace
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pennylane as qml
import numpy as np
from PIL import Image
from torchvision import transforms
import uuid
import time
import json
import training_tracker as tracker

# Configuration
N_QUBITS = 4
EPOCHS = 15
MAX_BATCHES = 60
FACE_QCNN_SAVE_PATH = 'models/best_face_qcnn.pth'
FACE_QCNN_LABELS_PATH = 'models/face_qcnn_labels.json'
os.makedirs('models', exist_ok=True)


class FaceQLayer(nn.Module):
    """Quantum layer for face recognition."""
    def __init__(self, n_qubits):
        super(FaceQLayer, self).__init__()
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

        self.qnode = _circuit
        self.weights1 = nn.Parameter(torch.randn(n_qubits, 3) * 0.1)
        self.weights2 = nn.Parameter(torch.randn(n_qubits, 3) * 0.1)

    def forward(self, x):
        q_out = self.qnode(x, self.weights1, self.weights2)
        return torch.stack(q_out).t() if isinstance(q_out, (list, tuple)) else q_out


class HybridFaceQCNN(nn.Module):
    """Hybrid Quantum-Classical CNN for multi-class face recognition."""
    def __init__(self, n_qubits=N_QUBITS, num_classes=2):
        super(HybridFaceQCNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(16), nn.MaxPool2d(2),   # → 32×32
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(32), nn.MaxPool2d(2),  # → 16×16
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(32), nn.MaxPool2d(2),  # → 8×8
        )
        self.pca = nn.Linear(32 * 8 * 8, n_qubits)
        self.qlayer = FaceQLayer(n_qubits)
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(n_qubits),
            nn.Linear(n_qubits, 32), nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        x = self.conv(x).view(x.size(0), -1)
        x = torch.sigmoid(self.pca(x)) * 2 * np.pi
        x = self.qlayer(x).to(torch.float32)
        return self.classifier(x)


class FaceDataset(Dataset):
    """Dataset that loads face images from RegisteredFace entries."""
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform or transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert('RGB')
        img = self.transform(img)
        return img, label


def get_face_samples():
    """
    Collect all registered face images and build (path, label_index) pairs.
    For single-person registration, adds a synthetic "Unknown" class so the
    model can learn binary classification (person vs. not-person).
    Returns: samples list, label_map dict {name: index}, num_classes int
    """
    faces = RegisteredFace.objects.all().order_by('name')
    name_to_idx = {}
    samples = []

    for face in faces:
        if face.name not in name_to_idx:
            name_to_idx[face.name] = len(name_to_idx)
        if os.path.exists(face.image_path):
            samples.append((face.image_path, name_to_idx[face.name]))

    num_classes = len(name_to_idx)

    # Single-person: add synthetic "Unknown" class for binary classification
    if num_classes == 1:
        unknown_dir = os.path.join(os.path.dirname(__file__), 'data', 'faces', '_unknown')
        os.makedirs(unknown_dir, exist_ok=True)
        name_to_idx['Unknown'] = 1
        num_unknown = max(len(samples), 5)
        for i in range(num_unknown):
            fpath = os.path.join(unknown_dir, f'synthetic_{i}.jpg')
            if i % 2 == 0:
                arr = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
            else:
                arr = np.full((64, 64, 3), np.random.randint(0, 255), dtype=np.uint8)
            Image.fromarray(arr).save(fpath, 'JPEG')
            samples.append((fpath, 1))
        num_classes = 2

    return samples, name_to_idx, num_classes


def train_face_qcnn(is_lab=False):
    """
    Trains the Hybrid Face QCNN on all registered face images.
    Progress is reported to training_tracker every batch.
    """
    TRACKER_KEY = 'Face_QCNN'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Face QCNN] Using device: {device}")

    samples, label_map, num_classes = get_face_samples()

    if num_classes < 2:
        raise ValueError("Need at least 1 registered person with images to train.")

    if len(samples) < 2:
        raise ValueError(f"Need at least 2 face images total. Found {len(samples)}.")

    # Unique save path per training run to prevent checkpoint collisions
    run_id = uuid.uuid4().hex[:8]
    save_path = f'models/face_qcnn_{run_id}.pth'
    labels_path = f'models/face_qcnn_{run_id}_labels.json'

    print(f"[Face QCNN] Training with {len(samples)} images across {num_classes} classes.")

    train_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((64, 64)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    # Duplicate samples to ensure enough data (augmentation makes them unique)
    augmented_samples = samples * max(1, 50 // len(samples))
    dataset = FaceDataset(augmented_samples, transform=train_transform)
    train_loader = DataLoader(dataset, batch_size=8, shuffle=True, drop_last=False)

    model = HybridFaceQCNN(n_qubits=N_QUBITS, num_classes=num_classes).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    batches_per_epoch = min(MAX_BATCHES, len(train_loader))
    tracker.start_training(TRACKER_KEY, total_epochs=EPOCHS, total_batches=batches_per_epoch)

    best_acc = 0
    best_loss = 0
    print("[Face QCNN] Starting Training...")

    for epoch in range(EPOCHS):
        model.train()
        correct = 0
        total = 0
        running_loss = 0

        for i, (data, target) in enumerate(train_loader):
            if i >= MAX_BATCHES:
                break
            data, target = data.to(device), target.to(device)

            t_batch = time.time()
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            batch_time = max(time.time() - t_batch, 1e-6)

            running_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)

            acc = 100. * correct / total if total > 0 else 0
            speed = data.size(0) / batch_time
            avg_loss = running_loss / (i + 1)

            tracker.update_batch(
                key=TRACKER_KEY,
                epoch=epoch + 1,
                batch=i + 1,
                loss=avg_loss,
                accuracy=acc,
                speed=speed,
            )

        avg_loss = running_loss / max(1, min(MAX_BATCHES, len(train_loader)))
        acc = 100. * correct / total if total > 0 else 0
        tracker.update_epoch(TRACKER_KEY, epoch + 1, avg_loss, acc)
        print(f"[Face QCNN] Epoch {epoch+1}: Loss {avg_loss:.4f}, Acc {acc:.2f}%")

        if acc > best_acc:
            best_acc = acc
            best_loss = avg_loss
            torch.save(model.state_dict(), save_path)
            with open(labels_path, 'w') as f:
                json.dump(label_map, f)
            FaceModelRegistry.objects.create(
                model_type="QCNN",
                accuracy=acc,
                num_classes=num_classes,
                num_samples=len(samples),
                loss=avg_loss,
                path=save_path,
                labels_json=json.dumps(label_map),
            )

    tracker.finish_training(TRACKER_KEY, best_acc, best_loss)
    print(f"[Face QCNN] Training Finished. Best Accuracy: {best_acc:.2f}%")


if __name__ == "__main__":
    train_face_qcnn()
