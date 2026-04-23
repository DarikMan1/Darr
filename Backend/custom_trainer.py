"""
custom_trainer.py
──────────────────
Handles training CatDog models on user-uploaded ZIP datasets.
Supports two folder/filename conventions:
  1. Folder-based:   cat/img1.jpg  dog/img1.jpg
  2. Filename-based: cat_001.jpg   my_dog_photo.jpg
"""

import os
import uuid
import time
import zipfile
import shutil

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, UnidentifiedImageError

import training_tracker as tracker

# Lazy-import model classes to avoid circular issues
CATDOG_CNN_SAVE_PATH  = 'models/best_catdog_cnn.pth'
CATDOG_QCNN_SAVE_PATH = 'models/best_catdog_qcnn.pth'
CUSTOM_EXTRACT_ROOT   = 'data/custom_uploads'
EPOCHS        = 10
MAX_BATCHES_QCNN = 40
MAX_BATCHES_CNN  = 60
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif'}

# Keywords (all lowercase)
CAT_KEYWORDS = {'cat', 'cats', 'kitten', 'kitty', 'feline'}
DOG_KEYWORDS = {'dog', 'dogs', 'puppy', 'pup', 'canine', 'hound'}


def _label_from_name(name: str):
    """Return 0 (cat), 1 (dog), or None if can't determine."""
    name = name.lower()
    if any(k in name for k in CAT_KEYWORDS):
        return 0
    if any(k in name for k in DOG_KEYWORDS):
        return 1
    return None


def extract_and_label(zip_path: str):
    """
    Extract a ZIP file and build a labelled sample list.

    Returns
    -------
    samples    : list of (abs_image_path, int_label) — label is 0=cat, 1=dog
    extract_dir: str — temp directory to clean up after training
    stats      : dict with cat_count, dog_count, skipped_count
    """
    extract_dir = os.path.join(CUSTOM_EXTRACT_ROOT, str(uuid.uuid4()))
    os.makedirs(extract_dir, exist_ok=True)

    # Extract only image files
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            for member in zf.infolist():
                ext = os.path.splitext(member.filename)[1].lower()
                if ext in IMAGE_EXTS and not member.filename.startswith('__MACOSX'):
                    zf.extract(member, extract_dir)
    except zipfile.BadZipFile:
        shutil.rmtree(extract_dir, ignore_errors=True)
        raise ValueError("The uploaded file is not a valid ZIP archive.")

    samples = []
    skipped = 0

    for root, _dirs, files in os.walk(extract_dir):
        # Determine folder-level label
        folder_label = None
        # Walk up path parts to find cat/dog folder
        parts = os.path.relpath(root, extract_dir).replace('\\', '/').split('/')
        for part in parts:
            lbl = _label_from_name(part)
            if lbl is not None:
                folder_label = lbl
                break

        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext not in IMAGE_EXTS:
                continue

            abs_path = os.path.join(root, fname)

            # Resolve label: folder takes priority, else filename
            label = folder_label if folder_label is not None else _label_from_name(fname)

            if label is None:
                skipped += 1
                continue

            samples.append((abs_path, label))

    cat_count = sum(1 for _, l in samples if l == 0)
    dog_count = sum(1 for _, l in samples if l == 1)

    stats = {
        'cat_count':     cat_count,
        'dog_count':     dog_count,
        'total':         len(samples),
        'skipped_count': skipped,
    }
    return samples, extract_dir, stats


# ── Custom Dataset ─────────────────────────────────────────────────────────────
class CustomImageDataset(Dataset):
    TRANSFORM = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert('RGB')
            return self.TRANSFORM(img), label
        except (UnidentifiedImageError, OSError):
            # Return black tensor on corrupt image
            return torch.zeros(3, 64, 64), label


# ── Training ───────────────────────────────────────────────────────────────────
def train_custom(samples: list, model_type: str = 'CNN', is_lab: bool = False):
    """
    Train a CatDog model on a custom image list.

    Parameters
    ----------
    samples    : list of (path, label)
    model_type : 'CNN' or 'QCNN'
    is_lab     : if True, saves as a lab entry (not main model)
    """
    # Django ORM is available because this is called from within Django process
    from application.models import CatDogModelRegistry
    from CatDog_CNN  import CatDogCNN
    from CatDog_QCNN import HybridCatDogQCNN, N_QUBITS

    tracker_key  = f'CatDog_{model_type}'
    device       = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    max_batches  = MAX_BATCHES_QCNN if model_type == 'QCNN' else MAX_BATCHES_CNN
    batch_size   = 16 if model_type == 'QCNN' else 32
    save_path    = CATDOG_QCNN_SAVE_PATH if model_type == 'QCNN' else CATDOG_CNN_SAVE_PATH

    dataset      = CustomImageDataset(samples)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    if model_type == 'QCNN':
        model = HybridCatDogQCNN(n_qubits=N_QUBITS).to(device)
    else:
        model = CatDogCNN().to(device)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    batches_per_epoch = min(max_batches, len(train_loader))
    tracker.start_training(tracker_key, total_epochs=EPOCHS, total_batches=batches_per_epoch)
    tracker.PROGRESS[tracker_key]['log'].append(
        f"📂 Custom dataset: {len(samples)} images ({sum(1 for _,l in samples if l==0)} cats, {sum(1 for _,l in samples if l==1)} dogs)"
    )

    best_acc  = 0.0
    best_loss = 0.0

    for epoch in range(EPOCHS):
        model.train()
        correct, total, running_loss = 0, 0, 0.0

        for i, (data, target) in enumerate(train_loader):
            if i >= max_batches:
                break
            data, target = data.to(device), target.to(device)

            t0 = time.time()
            optimizer.zero_grad()
            output = model(data)
            loss   = criterion(output, target)
            loss.backward()
            optimizer.step()
            elapsed = max(time.time() - t0, 1e-6)

            running_loss += loss.item()
            correct += output.argmax(1).eq(target).sum().item()
            total   += target.size(0)

            speed    = data.size(0) / elapsed
            avg_loss = running_loss / (i + 1)
            acc      = 100. * correct / total if total > 0 else 0

            tracker.update_batch(tracker_key, epoch + 1, i + 1, avg_loss, acc, speed)

        avg_loss = running_loss / max(1, min(max_batches, len(train_loader)))
        acc      = 100. * correct / total if total > 0 else 0
        tracker.update_epoch(tracker_key, epoch + 1, avg_loss, acc)

        if acc > best_acc:
            best_acc  = acc
            best_loss = avg_loss
            if is_lab:
                lab_path = f"models/lab_custom_{model_type.lower()}_{uuid.uuid4()}.pth"
                torch.save(model.state_dict(), lab_path)
                CatDogModelRegistry.objects.create(
                    model_type=model_type, accuracy=acc, train_size=len(samples),
                    loss=avg_loss, path=lab_path, is_lab=True
                )
                os.remove(lab_path)
            else:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save(model.state_dict(), save_path)
                CatDogModelRegistry.objects.create(
                    model_type=model_type, accuracy=acc, train_size=len(samples),
                    loss=avg_loss, path=save_path, is_lab=False
                )

    tracker.finish_training(tracker_key, best_acc, best_loss)
    return best_acc, len(samples)
