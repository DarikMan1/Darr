"""
Hybrid Quantum Convolutional Neural Network (QCNN) for MNIST Classification

This script implements a hybrid model combining classical CNNs with a quantum circuit
layer using PennyLane and PyTorch. It also includes a fully classical counterpart
for comparison. The models are trained on a subset of the MNIST dataset.
"""

# =============================================================================
# 1. Import Required Libraries
# =============================================================================
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pennylane as qml
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from rich.console import Console
from rich.progress import Progress, TextColumn, BarColumn, TaskProgressColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.panel import Panel
from rich.table import Table
import os
import json
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# =============================================================================
# 2. Load and Preprocess the MNIST Dataset
# =============================================================================
print("Loading MNIST dataset...")
(X_train_full, y_train_full), (X_test, y_test) = mnist.load_data()

# Normalize pixel values to range [0, 1]
X_train_full = X_train_full.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

# Add channel dimension (PyTorch expects [batch, channels, height, width])
X_train_full = X_train_full.reshape(X_train_full.shape[0], 1, 28, 28)
X_test = X_test.reshape(X_test.shape[0], 1, 28, 28)

# Convert labels to one-hot encoding
y_train_categorical = to_categorical(y_train_full, 10)
y_test_categorical = to_categorical(y_test, 10)

# Convert numpy arrays to PyTorch tensors
X_train_tensor = torch.tensor(X_train_full, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train_categorical, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test_categorical, dtype=torch.float32)

print(f"Training data shape: {X_train_tensor.shape}")
print(f"Test data shape: {X_test_tensor.shape}")
print("-" * 60)

# =============================================================================
# 3. Define the Hybrid QCNN Model
# =============================================================================

class QCNNLayer(nn.Module):
    """
    Quantum Convolutional Neural Network Layer.
    Encodes classical data into quantum states, applies parameterized quantum circuits,
    and measures expectation values.
    """
    def __init__(self, n_qubits):
        super(QCNNLayer, self).__init__()
        self.n_qubits = n_qubits
        self.dev = qml.device('default.qubit', wires=n_qubits)
        
        def _circuit(inputs, conv1_weights, conv2_weights, dense_weights):
            # Angle encoding: encode classical inputs as rotation angles
            for i in range(n_qubits):
                qml.RY(inputs[..., i], wires=i)
            
            # First convolutional layer (single qubit rotations)
            for i in range(n_qubits):
                qml.Rot(conv1_weights[i, 0], conv1_weights[i, 1], conv1_weights[i, 2], wires=i)
            
            # Entangling layer 1: CNOT gates on even indices
            for i in range(0, n_qubits-1, 2):
                qml.CNOT(wires=[i, i+1])
            
            # Second convolutional layer
            for i in range(n_qubits):
                qml.Rot(conv2_weights[i, 0], conv2_weights[i, 1], conv2_weights[i, 2], wires=i)
            
            # Entangling layer 2: CNOT gates on odd indices
            for i in range(1, n_qubits-1, 2):
                qml.CNOT(wires=[i, i+1])
            
            # Global entanglement
            qml.CNOT(wires=[0, n_qubits-1])
            
            # Dense layer
            for i in range(n_qubits):
                qml.Rot(dense_weights[i, 0], dense_weights[i, 1], dense_weights[i, 2], wires=i)
            
            # Measure PauliZ expectation values for each qubit
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
        
        self.qnode = qml.QNode(_circuit, self.dev, interface='torch')
        
        # Initialize trainable quantum parameters
        self.conv1_weights = nn.Parameter(torch.randn(n_qubits, 3) * 0.1)
        self.conv2_weights = nn.Parameter(torch.randn(n_qubits, 3) * 0.1)
        self.dense_weights = nn.Parameter(torch.randn(n_qubits, 3) * 0.1)
    
    def forward(self, inputs_batch):
        # PennyLane's Torch interface handles batched inputs automatically via broadcasting
        q_out = self.qnode(inputs_batch.to(torch.float32), self.conv1_weights, self.conv2_weights, self.dense_weights)
        return torch.stack(q_out).t() if isinstance(q_out, (list, tuple)) else q_out


class HybridQCNN(nn.Module):
    """
    Hybrid Quantum-Classical CNN.
    Classical CNN layers extract features, which are then passed through
    a quantum circuit layer followed by a classical classifier.
    """
    def __init__(self, n_qubits, n_classes=10):
        super(HybridQCNN, self).__init__()
        
        # Classical feature extraction layers
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        
        self.flat_size = 32 * 7 * 7  # After two max pooling layers
        
        # Dimension reduction to match number of qubits
        self.pca_layer = nn.Linear(self.flat_size, n_qubits)
        
        # Quantum layer
        self.qcnn_layer = QCNNLayer(n_qubits)
        
        # Classical classifier
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(n_qubits),
            nn.Linear(n_qubits, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes)
        )
    
    def forward(self, x):
        # Classical feature extraction
        x = self.conv(x)
        x = x.view(-1, self.flat_size)
        
        # Dimensionality reduction
        x = self.pca_layer(x)
        
        # Scale inputs to [0, 2π] range for quantum encoding
        x = 2 * np.pi * torch.sigmoid(x)
        
        # Quantum computation
        x = self.qcnn_layer(x)
        
        if x.dtype != torch.float32:
            x = x.to(torch.float32)
        
        # Classical classification
        x = self.classifier(x)
        
        return x


# =============================================================================
# 4. Define the Fully Classical Comparison Model
# =============================================================================

class FullyClassicalCNN(nn.Module):
    """
    Fully Classical CNN for comparison with the hybrid model.
    """
    def __init__(self, n_qubits=8, n_classes=10):
        super(FullyClassicalCNN, self).__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        
        self.flat_size = 32 * 7 * 7
        self.pca_layer = nn.Linear(self.flat_size, n_qubits)
        
        # Classical circuit (matches the quantum circuit's role)
        self.classical_circuit = nn.Sequential(
            nn.Linear(n_qubits, n_qubits),
            nn.ReLU(),
            nn.Linear(n_qubits, n_qubits),
            nn.ReLU(),
            nn.Linear(n_qubits, n_qubits),
            nn.Tanh()
        )
        
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(n_qubits),
            nn.Linear(n_qubits, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes)
        )
    
    def forward(self, x):
        x = self.conv(x)
        x = x.view(-1, self.flat_size)
        x = self.pca_layer(x)
        x = 2 * np.pi * torch.sigmoid(x)
        x = self.classical_circuit(x)
        
        if x.dtype != torch.float32:
            x = x.to(torch.float32)
        
        x = self.classifier(x)
        return x


# =============================================================================
# 5. Training Function for a Model
# =============================================================================

def train_model(model_class, model_name, n_qubits=8, num_epochs=20, learning_rate=0.001):
    """
    Train a given model and save training history.
    
    Args:
        model_class: The model class to instantiate
        model_name: String identifier for the model (used for saving files)
        n_qubits: Number of qubits for the quantum/classical layer
        num_epochs: Number of training epochs
        learning_rate: Learning rate for Adam optimizer
    
    Returns:
        history: Dictionary containing training metrics
        best_val_acc: Best validation accuracy achieved
        best_epoch: Epoch index of best validation accuracy
    """
    console = Console()
    
    # Create data subset (1000 samples for faster training, 80/20 train/val split)
    limit = 1000
    val_size = int(0.2 * limit)
    
    X_train_limited = X_train_tensor[:limit-val_size]
    y_train_limited = y_train_tensor[:limit-val_size]
    X_val = X_train_tensor[limit-val_size:limit]
    y_val = y_train_tensor[limit-val_size:limit]
    
    train_dataset = TensorDataset(X_train_limited, y_train_limited)
    val_dataset = TensorDataset(X_val, y_val)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Initialize model, loss function, optimizer
    model = model_class(n_qubits)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    console.print(Panel.fit(f"[bold cyan]{model_name} Training[/bold cyan]", border_style="green"))
    console.print(f"[green]Using device:[/green] [yellow]{device}[/yellow]")
    
    # History tracking
    history = {
        'batch_loss': [],
        'epoch_loss': [],
        'epoch_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_acc = 0.0
    best_epoch = 0
    
    # Create directory for saving models
    os.makedirs('model_history', exist_ok=True)
    
    for epoch in range(num_epochs):
        # ----- Training Phase -----
        with Progress(
            TextColumn("[bold blue]{task.description}"),
            BarColumn(bar_width=40),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console
        ) as progress:
            model.train()
            train_task = progress.add_task(f"[cyan]Epoch {epoch+1}/{num_epochs} - Training", total=len(train_loader))
            epoch_loss = 0.0
            correct = 0
            total = 0
            
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, torch.argmax(labels, dim=1))
                loss.backward()
                optimizer.step()
                
                batch_loss = loss.item()
                epoch_loss += batch_loss
                history['batch_loss'].append(batch_loss)
                
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == torch.argmax(labels, dim=1)).sum().item()
                
                progress.update(train_task, advance=1, description=f"[cyan]Epoch {epoch+1}/{num_epochs} - Training - Loss: {batch_loss:.4f}")
            
            train_accuracy = 100 * correct / total
            history['epoch_loss'].append(epoch_loss / len(train_loader))
            history['epoch_acc'].append(train_accuracy)
        
        # ----- Validation Phase -----
        with Progress(
            TextColumn("[bold green]{task.description}"),
            BarColumn(bar_width=40),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            console=console
        ) as progress:
            model.eval()
            val_task = progress.add_task("[green]Validation", total=len(val_loader))
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = model(inputs)
                    loss = criterion(outputs, torch.argmax(labels, dim=1))
                    
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == torch.argmax(labels, dim=1)).sum().item()
                    
                    progress.update(val_task, advance=1)
            
            val_accuracy = 100 * val_correct / val_total
            history['val_loss'].append(val_loss / len(val_loader))
            history['val_acc'].append(val_accuracy)
        
        # Display epoch results
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Metric", style="dim")
        table.add_column("Training", justify="right")
        table.add_column("Validation", justify="right")
        table.add_row("Loss", f"{epoch_loss/len(train_loader):.4f}", f"{val_loss/len(val_loader):.4f}")
        table.add_row("Accuracy", f"{train_accuracy:.2f}%", f"{val_accuracy:.2f}%")
        console.print(table)
        
        # Save best model
        if val_accuracy > best_val_acc:
            best_val_acc = val_accuracy
            best_epoch = epoch
            torch.save(model.state_dict(), f'model_history/best_{model_name.lower().replace(" ", "_")}_model.pth')
            console.print(f"[bold green]New best model saved! Validation accuracy: {val_accuracy:.2f}%[/bold green]")
    
    # Save training history
    with open(f'model_history/{model_name.lower().replace(" ", "_")}_history.json', 'w') as f:
        json.dump(history, f)
    
    # Plot training curves
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 2, 1)
    plt.plot(history['batch_loss'])
    plt.title('Batch Loss')
    plt.xlabel('Batch')
    plt.ylabel('Loss')
    
    plt.subplot(2, 2, 2)
    plt.plot(history['epoch_loss'], 'o-', label='Training')
    plt.plot(history['val_loss'], 'o-', label='Validation')
    plt.title('Loss per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(2, 2, 3)
    plt.plot(history['epoch_acc'], 'o-', label='Training')
    plt.plot(history['val_acc'], 'o-', label='Validation')
    plt.axvline(x=best_epoch, color='r', linestyle='--', label=f'Best Epoch ({best_epoch+1})')
    plt.title('Accuracy per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    
    plt.subplot(2, 2, 4)
    plt.plot(history['val_acc'], 'o-', color='green')
    plt.axhline(y=best_val_acc, color='r', linestyle='--', label=f'Best: {best_val_acc:.2f}%')
    plt.title('Best Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(f'model_history/{model_name.lower().replace(" ", "_")}_training_history.png')
    plt.show()
    
    console.print(Panel.fit(f"[bold green]Training Complete![/bold green]\nBest validation accuracy: {best_val_acc:.2f}% at epoch {best_epoch+1}", border_style="green"))
    
    return history, best_val_acc, best_epoch


# =============================================================================
# 6. Evaluation Function
# =============================================================================

def evaluate_model(model, model_name, test_loader, criterion, device):
    """
    Evaluate a trained model on the test dataset.
    
    Returns:
        Dictionary containing evaluation metrics and predictions.
    """
    model.eval()
    test_loss = 0.0
    test_correct = 0
    test_total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, torch.argmax(labels, dim=1))
            
            test_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            test_total += labels.size(0)
            test_correct += (predicted == torch.argmax(labels, dim=1)).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(torch.argmax(labels, dim=1).cpu().numpy())
    
    test_accuracy = 100 * test_correct / test_total
    avg_loss = test_loss / len(test_loader)
    
    return {
        'accuracy': test_accuracy,
        'loss': avg_loss,
        'correct': test_correct,
        'total': test_total,
        'predictions': all_preds,
        'labels': all_labels
    }


# =============================================================================
# 7. Main Execution
# =============================================================================

def main():
    console = Console()
    n_qubits = 8
    num_epochs = 20
    learning_rate = 0.001
    
    # Create test loader
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    criterion = nn.CrossEntropyLoss()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # ========== Train Hybrid QCNN ==========
    console.print("\n[bold magenta]" + "="*60 + "[/bold magenta]")
    console.print("[bold magenta]Phase 1: Training Hybrid QCNN Model[/bold magenta]")
    console.print("[bold magenta]" + "="*60 + "[/bold magenta]\n")
    
    hybrid_history, hybrid_best_acc, hybrid_best_epoch = train_model(
        HybridQCNN, "Hybrid QCNN", n_qubits, num_epochs, learning_rate
    )
    
    # Load best hybrid model and evaluate
    hybrid_model = HybridQCNN(n_qubits)
    hybrid_model.load_state_dict(torch.load('model_history/best_hybrid_qcnn_model.pth'))
    hybrid_model.to(device)
    
    hybrid_results = evaluate_model(hybrid_model, "Hybrid QCNN", test_loader, criterion, device)
    
    console.print("\n[bold green]Hybrid QCNN Test Results:[/bold green]")
    console.print(f"  Test Accuracy: {hybrid_results['accuracy']:.2f}%")
    console.print(f"  Test Loss: {hybrid_results['loss']:.4f}")
    console.print(f"  Correct Predictions: {hybrid_results['correct']} / {hybrid_results['total']}")
    
    # ========== Train Fully Classical CNN ==========
    console.print("\n[bold magenta]" + "="*60 + "[/bold magenta]")
    console.print("[bold magenta]Phase 2: Training Fully Classical CNN Model[/bold magenta]")
    console.print("[bold magenta]" + "="*60 + "[/bold magenta]\n")
    
    classical_history, classical_best_acc, classical_best_epoch = train_model(
        FullyClassicalCNN, "Fully Classical CNN", n_qubits, num_epochs, learning_rate
    )
    
    # Load best classical model and evaluate
    classical_model = FullyClassicalCNN(n_qubits)
    classical_model.load_state_dict(torch.load('model_history/best_fully_classical_cnn_model.pth'))
    classical_model.to(device)
    
    classical_results = evaluate_model(classical_model, "Fully Classical CNN", test_loader, criterion, device)
    
    console.print("\n[bold green]Fully Classical CNN Test Results:[/bold green]")
    console.print(f"  Test Accuracy: {classical_results['accuracy']:.2f}%")
    console.print(f"  Test Loss: {classical_results['loss']:.4f}")
    console.print(f"  Correct Predictions: {classical_results['correct']} / {classical_results['total']}")
    
    # ========== WINNER DECLARATION ==========
    console.print("\n[bold yellow]" + "="*60 + "[/bold yellow]")
    console.print("[bold yellow]🏆 FINAL VERDICT: QCNN vs CNN BATTLE 🏆[/bold yellow]")
    console.print("[bold yellow]" + "="*60 + "[/bold yellow]\n")
    
    # Determine the winner
    if hybrid_results['accuracy'] > classical_results['accuracy']:
        winner = "HYBRID QCNN"
        winner_color = "cyan"
        winner_icon = "⚛️"
        advantage = hybrid_results['accuracy'] - classical_results['accuracy']
        conclusion = "The Quantum Hybrid model outperformed the Classical CNN!"
    elif classical_results['accuracy'] > hybrid_results['accuracy']:
        winner = "CLASSICAL CNN"
        winner_color = "green"
        winner_icon = "💻"
        advantage = classical_results['accuracy'] - hybrid_results['accuracy']
        conclusion = "The Classical CNN outperformed the Quantum Hybrid model!"
    else:
        winner = "TIE"
        winner_color = "yellow"
        winner_icon = "🤝"
        advantage = 0
        conclusion = "Both models performed equally!"
    
    # Create winner announcement table
    winner_table = Table(show_header=True, header_style=f"bold {winner_color}")
    winner_table.add_column("Metric", style="dim")
    winner_table.add_column("Hybrid QCNN", justify="right", style="cyan")
    winner_table.add_column("Classical CNN", justify="right", style="green")
    winner_table.add_column("Winner", justify="center", style=winner_color)
    
    winner_table.add_row(
        "Test Accuracy", 
        f"{hybrid_results['accuracy']:.2f}%", 
        f"{classical_results['accuracy']:.2f}%",
        f"{winner_icon} {winner} {winner_icon}"
    )
    winner_table.add_row(
        "Test Loss", 
        f"{hybrid_results['loss']:.4f}", 
        f"{classical_results['loss']:.4f}",
        f"{winner_icon} {winner} {winner_icon}"
    )
    
    console.print(winner_table)
    
    # Training Summary Table
    console.print("\n[bold cyan]📊 Training Summary (Limited Data: 800 training samples)[/bold cyan]\n")
    
    training_table = Table(show_header=True, header_style="bold blue")
    training_table.add_column("Metric", style="dim")
    training_table.add_column("Hybrid QCNN", justify="right", style="cyan")
    training_table.add_column("Classical CNN", justify="right", style="green")
    
    training_table.add_row("Training Samples", "800", "800")
    training_table.add_row("Validation Samples", "200", "200")
    training_table.add_row("Test Samples", "10,000", "10,000")
    training_table.add_row("Epochs Trained", f"{num_epochs}", f"{num_epochs}")
    training_table.add_row("Best Validation Accuracy", f"{hybrid_best_acc:.2f}%", f"{classical_best_acc:.2f}%")
    training_table.add_row("Best Validation Epoch", f"{hybrid_best_epoch + 1}", f"{classical_best_epoch + 1}")
    
    console.print(training_table)
    
    # Final Conclusion Panel
    console.print(Panel.fit(
        f"[bold {winner_color}]{winner_icon} WINNER: {winner} {winner_icon}[/bold {winner_color}]\n\n"
        f"[bold]Data Context:[/bold] Limited dataset (only 800 training images)\n"
        f"[bold]Hybrid QCNN Accuracy:[/bold] {hybrid_results['accuracy']:.2f}%\n"
        f"[bold]Classical CNN Accuracy:[/bold] {classical_results['accuracy']:.2f}%\n"
        f"[bold]Performance Gap:[/bold] {advantage:.2f}%\n\n"
        f"[bold]Conclusion:[/bold] {conclusion}\n\n"
        f"[dim]Note: With very small datasets, Quantum models may show advantages in feature extraction due to their ability to capture complex correlations in higher-dimensional spaces. With larger datasets, classical models often catch up.[/dim]",
        border_style=winner_color,
        title="🏆 FINAL VERDICT 🏆",
        padding=(1, 2)
    ))
    
    # ========== Comparative Analysis ==========
    console.print("\n[bold magenta]" + "="*60 + "[/bold magenta]")
    console.print("[bold magenta]Phase 3: Detailed Comparative Analysis[/bold magenta]")
    console.print("[bold magenta]" + "="*60 + "[/bold magenta]\n")
    
    # Classification reports
    hybrid_report = classification_report(hybrid_results['labels'], hybrid_results['predictions'], output_dict=True)
    classical_report = classification_report(classical_results['labels'], classical_results['predictions'], output_dict=True)
    
    # Create comparison table
    comparison_table = Table(show_header=True, header_style="bold cyan")
    comparison_table.add_column("Metric", style="dim")
    comparison_table.add_column("Hybrid QCNN", justify="right", style="cyan")
    comparison_table.add_column("Fully Classical CNN", justify="right", style="green")
    comparison_table.add_column("Difference", justify="right", style="yellow")
    
    diff_accuracy = hybrid_results['accuracy'] - classical_results['accuracy']
    diff_loss = hybrid_results['loss'] - classical_results['loss']
    diff_correct = hybrid_results['correct'] - classical_results['correct']
    
    comparison_table.add_row("Test Accuracy", f"{hybrid_results['accuracy']:.2f}%", f"{classical_results['accuracy']:.2f}%", f"{diff_accuracy:+.2f}%")
    comparison_table.add_row("Test Loss", f"{hybrid_results['loss']:.4f}", f"{classical_results['loss']:.4f}", f"{diff_loss:+.4f}")
    comparison_table.add_row("Correct Predictions", f"{hybrid_results['correct']}", f"{classical_results['correct']}", f"{diff_correct:+d}")
    
    console.print(Panel.fit("[bold cyan]Model Performance Comparison[/bold cyan]", border_style="cyan"))
    console.print(comparison_table)
    
    # Generate visual comparison plots
    # Loss and accuracy comparison
    plt.figure(figsize=(14, 6))
    
    plt.subplot(1, 2, 1)
    plt.plot(hybrid_history['epoch_loss'], 'o-', label='Hybrid - Train')
    plt.plot(hybrid_history['val_loss'], 'o-', label='Hybrid - Val')
    plt.plot(classical_history['epoch_loss'], 's--', label='Classical - Train')
    plt.plot(classical_history['val_loss'], 's--', label='Classical - Val')
    plt.title('Loss Comparison')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(hybrid_history['epoch_acc'], 'o-', label='Hybrid - Train')
    plt.plot(hybrid_history['val_acc'], 'o-', label='Hybrid - Val')
    plt.plot(classical_history['epoch_acc'], 's--', label='Classical - Train')
    plt.plot(classical_history['val_acc'], 's--', label='Classical - Val')
    plt.title('Accuracy Comparison')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('model_history/comparison_plots.png')
    plt.show()
    
    # Confusion matrices comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    cm_hybrid = confusion_matrix(hybrid_results['labels'], hybrid_results['predictions'])
    sns.heatmap(cm_hybrid, annot=False, fmt='d', cmap='Blues', ax=axes[0])
    axes[0].set_title('Hybrid QCNN Confusion Matrix')
    axes[0].set_xlabel('Predicted Label')
    axes[0].set_ylabel('True Label')
    
    cm_classical = confusion_matrix(classical_results['labels'], classical_results['predictions'])
    sns.heatmap(cm_classical, annot=False, fmt='d', cmap='Greens', ax=axes[1])
    axes[1].set_title('Fully Classical CNN Confusion Matrix')
    axes[1].set_xlabel('Predicted Label')
    axes[1].set_ylabel('True Label')
    
    plt.tight_layout()
    plt.savefig('model_history/confusion_matrices_comparison.png')
    plt.show()
    
    # Class-wise F1 score comparison
    digit_classes = sorted([k for k in hybrid_report.keys() if k.isdigit()])
    hybrid_f1 = [hybrid_report[d]['f1-score'] for d in digit_classes]
    classical_f1 = [classical_report[d]['f1-score'] for d in digit_classes]
    
    plt.figure(figsize=(12, 6))
    x = np.arange(len(digit_classes))
    width = 0.35
    
    plt.bar(x - width/2, hybrid_f1, width, label='Hybrid QCNN', color='blue', alpha=0.7)
    plt.bar(x + width/2, classical_f1, width, label='Fully Classical CNN', color='green', alpha=0.7)
    plt.xlabel('Digit Class')
    plt.ylabel('F1 Score')
    plt.title('Class-wise F1 Score Comparison')
    plt.xticks(x, digit_classes)
    plt.legend()
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('model_history/f1_score_comparison.png')
    plt.show()
    
    console.print("\n[bold green]All results have been saved to the 'model_history' directory![/bold green]")
    
    return {
        'hybrid': hybrid_results,
        'classical': classical_results,
        'hybrid_history': hybrid_history,
        'classical_history': classical_history,
        'improvement': advantage,
        'winner': winner,
        'winner_accuracy': max(hybrid_results['accuracy'], classical_results['accuracy'])
    }


if __name__ == "__main__":
    results = main()
    
    # Final summary print
    print("\n" + "="*70)
    print(f"🏆 FINAL SUMMARY: {results['winner']} WON with {results['winner_accuracy']:.2f}% accuracy! 🏆")
    print("="*70)
    print(f"\n📊 Quick Recap:")
    print(f"   • Training Data: 800 images (limited dataset)")
    print(f"   • Hybrid QCNN: {results['hybrid']['accuracy']:.2f}%")
    print(f"   • Classical CNN: {results['classical']['accuracy']:.2f}%")
    print(f"   • Gap: {abs(results['hybrid']['accuracy'] - results['classical']['accuracy']):.2f}%")
    
    if results['winner'] == "HYBRID QCNN":
        print(f"\n✨ The Quantum Hybrid model showed better performance on limited data!")
        print(f"   This suggests quantum circuits may have an advantage when training data is scarce.")
    else:
        print(f"\n💻 The Classical model performed better on this dataset.")
        print(f"   With more data, the gap might change significantly.")