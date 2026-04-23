import os
import django

if __name__ == "__main__":
    # Initialize Django environment for standalone execution
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'Backend.settings')
    django.setup()

from application.models import ModelRegistry, LabResult # Updated import path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pennylane as qml
import numpy as np
from torchvision import datasets, transforms
import uuid # For unique filenames

# Configuration
N_QUBITS = 8
EPOCHS = 10 # You can increase this for better accuracy
MODEL_SAVE_PATH = 'models/best_qcnn.pth'
os.makedirs('models', exist_ok=True)

class QCNNLayer(nn.Module):
    def __init__(self, n_qubits):
        super(QCNNLayer, self).__init__()
        self.n_qubits = n_qubits
        self.dev = qml.device('default.qubit', wires=n_qubits)
        
        @qml.qnode(self.dev, interface='torch')
        def _circuit(inputs, conv1_weights, conv2_weights, dense_weights):
            # Angle encoding with broadcasting support
            for i in range(n_qubits):
                qml.RY(inputs[..., i], wires=i)
            
            # Variational layers
            for i in range(n_qubits):
                qml.Rot(*conv1_weights[i], wires=i)
            for i in range(0, n_qubits-1, 2):
                qml.CNOT(wires=[i, i+1])
            for i in range(n_qubits):
                qml.Rot(*conv2_weights[i], wires=i)
            qml.CNOT(wires=[0, n_qubits-1])
            
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
        
        self.qnode = _circuit
        self.conv1_weights = nn.Parameter(torch.randn(n_qubits, 3) * 0.1)
        self.conv2_weights = nn.Parameter(torch.randn(n_qubits, 3) * 0.1)
        self.dense_weights = nn.Parameter(torch.randn(n_qubits, 3) * 0.1)

    def forward(self, x):
        q_out = self.qnode(x, self.conv1_weights, self.conv2_weights, self.dense_weights)
        return torch.stack(q_out).t() if isinstance(q_out, (list, tuple)) else q_out

class HybridQCNN(nn.Module):
    def __init__(self, n_qubits=N_QUBITS):
        super(HybridQCNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.pca = nn.Linear(32 * 7 * 7, n_qubits)
        self.qcnn = QCNNLayer(n_qubits)
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(n_qubits),
            nn.Linear(n_qubits, 64), nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        x = self.conv(x).view(x.size(0), -1)
        x = torch.sigmoid(self.pca(x)) * 2 * np.pi
        x = self.qcnn(x).to(torch.float32)
        return self.classifier(x)

def train_qcnn(train_size=1000, is_lab=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load MNIST
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    full_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    
    # Create variable subset
    indices = torch.randperm(len(full_dataset))[:train_size]
    subset = torch.utils.data.Subset(full_dataset, indices)
    train_loader = DataLoader(subset, batch_size=32, shuffle=True)
    
    model = HybridQCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0
    print("Starting QCNN Training...")
    
    for epoch in range(EPOCHS):
        model.train()
        correct = 0
        total = 0
        running_loss = 0
        
        for i, (data, target) in enumerate(train_loader):
            if i > 50: break # Limit training for quick testing
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)
            
        acc = 100. * correct / total
        avg_loss = running_loss / 50
        print(f"Epoch {epoch+1}: Loss {avg_loss:.4f}, Acc {acc:.2f}%")
        
        if acc > best_acc:
            best_acc = acc
            if is_lab:
                # For lab experiments, save to a unique temporary path and then delete
                lab_model_path = f"models/lab_qcnn_{uuid.uuid4()}.pth"
                torch.save(model.state_dict(), lab_model_path)
                LabResult.objects.create(
                    model_type="QCNN",
                    accuracy=acc,
                    train_size=train_size,
                    loss=avg_loss,
                    path=lab_model_path # Record path even if deleted
                )
                os.remove(lab_model_path) # Delete the temporary file
                print(f"QCNN Lab model saved to {lab_model_path} and then deleted.")
            else:
                # For main models, save to the designated path and keep it
                torch.save(model.state_dict(), MODEL_SAVE_PATH)
                ModelRegistry.objects.create(
                    model_type="QCNN",
                    accuracy=acc,
                    train_size=train_size,
                    loss=avg_loss,
                    path=MODEL_SAVE_PATH
                )
    print(f"QCNN Training Finished. Best Accuracy: {best_acc:.2f}%")

if __name__ == "__main__":
    train_qcnn()