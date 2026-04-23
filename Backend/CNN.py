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
from torch.utils.data import DataLoader
import uuid # For unique filenames
from torchvision import datasets, transforms

EPOCHS = 10
MODEL_SAVE_PATH = 'models/best_cnn.pth'
os.makedirs('models', exist_ok=True)

class FullyClassicalCNN(nn.Module):
    def __init__(self):
        super(FullyClassicalCNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=5), # Further simplified to 4 filters, no ReLU
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Linear(4 * 12 * 12, 10) # Adjusted input size for the new filter count
        )

    def forward(self, x):
        x = self.conv(x).view(x.size(0), -1)
        return self.classifier(x)

def train_cnn(train_size=1000, is_lab=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    full_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    
    # Create variable subset
    indices = torch.randperm(len(full_dataset))[:train_size]
    subset = torch.utils.data.Subset(full_dataset, indices)
    train_loader = DataLoader(subset, batch_size=32, shuffle=True)
    
    model = FullyClassicalCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0
    print("Starting CNN Training...")
    
    for epoch in range(EPOCHS):
        model.train()
        correct = 0
        total = 0
        running_loss = 0
        
        for i, (data, target) in enumerate(train_loader):
            if i > 50: break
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
                lab_model_path = f"models/lab_cnn_{uuid.uuid4()}.pth"
                torch.save(model.state_dict(), lab_model_path)
                LabResult.objects.create(
                    model_type="CNN",
                    accuracy=acc,
                    train_size=train_size,
                    loss=avg_loss,
                    path=lab_model_path # Record path even if deleted
                )
                os.remove(lab_model_path) # Delete the temporary file
                print(f"CNN Lab model saved to {lab_model_path} and then deleted.")
            else:
                # For main models, save to the designated path and keep it
                torch.save(model.state_dict(), MODEL_SAVE_PATH)
                # Register using Django ORM
                ModelRegistry.objects.create(
                    model_type="CNN",
                    accuracy=acc,
                    train_size=train_size,
                    loss=avg_loss,
                    path=MODEL_SAVE_PATH
                )
    print(f"CNN Training Finished. Best Accuracy: {best_acc:.2f}%")

if __name__ == "__main__":
    train_cnn()