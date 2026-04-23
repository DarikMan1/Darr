from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from rest_framework.parsers import MultiPartParser, FormParser
from .models import ModelRegistry, LabResult, CatDogModelRegistry, RegisteredFace, FaceModelRegistry
from .serializers import (
    ModelRegistrySerializer, LabResultSerializer, CatDogModelRegistrySerializer,
    RegisteredFaceSerializer, FaceModelRegistrySerializer,
)
from QCNN import train_qcnn, HybridQCNN, N_QUBITS
from CNN import train_cnn, FullyClassicalCNN
from CatDog_CNN import train_catdog_cnn, CatDogCNN
from CatDog_QCNN import train_catdog_qcnn, HybridCatDogQCNN, N_QUBITS as CATDOG_N_QUBITS
from Face_CNN import train_face_cnn, FaceCNN
from Face_QCNN import train_face_qcnn, HybridFaceQCNN, N_QUBITS as FACE_N_QUBITS
import threading
import torch
import torch.nn.functional as F
import base64
import io
import os
import json
import time
from PIL import Image
from torchvision import transforms
import training_tracker as tracker

# Global training status tracker
TRAINING_STATUS = {
    'QCNN': False,
    'CNN': False,
    'CatDog_QCNN': False,
    'CatDog_CNN': False,
    'Face_QCNN': False,
    'Face_CNN': False,
}

def _safe_torch_load(path):
    """Load a model state dict safely, handling both old and new PyTorch versions."""
    try:
        return torch.load(path, map_location=torch.device('cpu'), weights_only=True)
    except TypeError:
        # Older PyTorch versions don't have weights_only parameter
        return torch.load(path, map_location=torch.device('cpu'))

def run_training_wrapper(model_type, train_func, train_size, is_lab):
    """Wraps the training function to update the status tracker and progress tracker."""
    TRAINING_STATUS[model_type] = True
    try:
        train_func(train_size=train_size, is_lab=is_lab)
    except Exception as e:
        print(f"[ERROR] Training {model_type} failed: {e}")
        tracker.error_training(model_type, str(e))
    finally:
        TRAINING_STATUS[model_type] = False

class TrainModelView(APIView):
    """
    Triggers training for QCNN or CNN (MNIST).
    Training runs in a background thread to prevent API timeout.
    """
    def post(self, request):
        model_type = request.data.get('model_type')
        train_size = int(request.data.get('train_size', 1000))
        is_lab = bool(request.data.get('is_lab', False))
        
        if model_type not in ['QCNN', 'CNN']:
            return Response({"error": "Invalid model type. Choose 'QCNN' or 'CNN'."}, status=status.HTTP_400_BAD_REQUEST)
        
        if TRAINING_STATUS[model_type]:
            return Response({"message": f"{model_type} is already training."}, status=status.HTTP_409_CONFLICT)

        train_func = train_qcnn if model_type == 'QCNN' else train_cnn
        thread = threading.Thread(target=run_training_wrapper, args=(model_type, train_func, train_size, is_lab))
        thread.daemon = True
        thread.start()
        
        return Response({"message": f"{model_type} training started in background"}, status=status.HTTP_202_ACCEPTED)

class TrainingStatusView(APIView):
    """Returns the current training status of all models."""
    def get(self, request):
        return Response(TRAINING_STATUS)

class LabHistoryView(APIView):
    """Returns lab experiment results."""
    def get(self, request):
        results = LabResult.objects.all().order_by('-timestamp')
        serializer = LabResultSerializer(results, many=True)
        return Response(serializer.data)

class ModelHistoryView(APIView):
    """Returns a list of all trained MNIST models and their metrics."""
    def get(self, request):
        models = ModelRegistry.objects.all().order_by('-timestamp')
        serializer = ModelRegistrySerializer(models, many=True)
        return Response(serializer.data)

def _preprocess_canvas_to_mnist(img_bytes):
    """
    Preprocesses a canvas-drawn digit image to match the MNIST format exactly.
    
    MNIST digits are:
    - 28x28 grayscale
    - White digit on black background
    - Centered by center-of-mass in a ~20x20 bounding box within the 28x28 image
    - Normalized with mean=0.1307, std=0.3081
    
    Canvas images are RGBA PNGs with black background and white strokes.
    This function replicates the MNIST preprocessing pipeline.
    """
    import numpy as np
    from scipy import ndimage  # for center-of-mass calculation

    # 1. Open the image and composite onto a black background
    #    (handles any transparency in the RGBA PNG correctly)
    img = Image.open(io.BytesIO(img_bytes)).convert('RGBA')
    background = Image.new('RGBA', img.size, (0, 0, 0, 255))
    img = Image.alpha_composite(background, img).convert('L')
    
    # 2. Convert to numpy array for processing
    img_array = np.array(img, dtype=np.float32)
    
    # 3. Binarize with a threshold to remove noise
    #    (pixels > 50 are considered part of the digit)
    threshold = 50
    img_array[img_array < threshold] = 0
    
    # 4. Find the bounding box of the digit
    rows = np.any(img_array > 0, axis=1)
    cols = np.any(img_array > 0, axis=0)
    
    if not rows.any() or not cols.any():
        # Empty canvas — return a blank 28x28 tensor
        blank = Image.new('L', (28, 28), 0)
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        return transform(blank).unsqueeze(0)
    
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    
    # 5. Crop to the bounding box of the digit
    digit = img_array[rmin:rmax+1, cmin:cmax+1]
    
    # 6. Resize the digit to fit within a 20x20 box (MNIST standard)
    #    while preserving aspect ratio
    h, w = digit.shape
    if h > w:
        new_h = 20
        new_w = max(1, int(round(w * 20.0 / h)))
    else:
        new_w = 20
        new_h = max(1, int(round(h * 20.0 / w)))
    
    digit_img = Image.fromarray(digit.astype(np.uint8))
    digit_img = digit_img.resize((new_w, new_h), Image.LANCZOS)
    digit_resized = np.array(digit_img, dtype=np.float32)
    
    # 7. Center the digit by center-of-mass in a 28x28 image
    #    (this is exactly what MNIST does)
    canvas_28 = np.zeros((28, 28), dtype=np.float32)
    
    # Calculate center of mass of the resized digit
    cy, cx = ndimage.center_of_mass(digit_resized)
    
    # Place the digit so its center of mass aligns with (14, 14)
    offset_y = int(round(14 - cy))
    offset_x = int(round(14 - cx))
    
    # Calculate paste coordinates with boundary clamping
    y1 = max(0, offset_y)
    x1 = max(0, offset_x)
    y2 = min(28, offset_y + new_h)
    x2 = min(28, offset_x + new_w)
    
    # Source coordinates
    sy1 = max(0, -offset_y)
    sx1 = max(0, -offset_x)
    sy2 = sy1 + (y2 - y1)
    sx2 = sx1 + (x2 - x1)
    
    canvas_28[y1:y2, x1:x2] = digit_resized[sy1:sy2, sx1:sx2]
    
    # 8. Normalize pixel values to [0, 1] range before applying MNIST normalization
    canvas_28 = canvas_28 / 255.0
    
    # 9. Convert to PIL Image, then apply the same transform as training
    final_img = Image.fromarray((canvas_28 * 255).astype(np.uint8), mode='L')
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    return transform(final_img).unsqueeze(0)


class PredictDigitView(APIView):
    """
    Receives a Base64 image from the drawing pad and returns 
    predictions from the best QCNN and CNN models.
    """
    def post(self, request):
        image_data = request.data.get('image')
        if not image_data:
            return Response({"error": "No image data provided"}, status=status.HTTP_400_BAD_REQUEST)

        try:
            if "base64," in image_data:
                image_data = image_data.split("base64,")[1]
            
            img_bytes = base64.b64decode(image_data)
            
            # Use the MNIST-matched preprocessing pipeline
            img_tensor = _preprocess_canvas_to_mnist(img_bytes)

            results = {}
            
            for m_type in ['QCNN', 'CNN']:
                best_model_entry = ModelRegistry.objects.filter(model_type=m_type).order_by('-accuracy', '-timestamp').first()
                
                if not best_model_entry:
                    results[m_type] = {"error": "Model not trained yet"}
                    continue

                if m_type == 'QCNN':
                    model = HybridQCNN(n_qubits=N_QUBITS)
                else:
                    model = FullyClassicalCNN()
                
                try:
                    model.load_state_dict(_safe_torch_load(best_model_entry.path))
                    model.eval()
                    
                    start_time = time.time()
                    with torch.no_grad():
                        output = model(img_tensor)
                        probabilities = F.softmax(output, dim=1).numpy()[0]
                    end_time = time.time()

                    results[m_type] = {
                        "prediction": int(probabilities.argmax()),
                        "confidence": float(probabilities.max()),
                        "all_scores": probabilities.tolist(),
                        "inference_time_ms": round((end_time - start_time) * 1000, 2)
                    }
                except Exception as e:
                    results[m_type] = {"error": f"Error loading model: {str(e)}"}

            return Response(results)

        except Exception as e:
            return Response({"error": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


# ─────────────────────────────────────────────────────────────────────────────
# NEW: Cat vs Dog APIs
# ─────────────────────────────────────────────────────────────────────────────

class TrainCatDogView(APIView):
    """
    Triggers training for CatDog_QCNN or CatDog_CNN on the Cats vs Dogs dataset.
    Training runs in a background thread to prevent API timeout.
    """
    def post(self, request):
        model_type = request.data.get('model_type')  # 'QCNN' or 'CNN'
        train_size = int(request.data.get('train_size', 1000))
        is_lab = bool(request.data.get('is_lab', False))

        if model_type not in ['QCNN', 'CNN']:
            return Response({"error": "Invalid model type. Choose 'QCNN' or 'CNN'."}, status=status.HTTP_400_BAD_REQUEST)

        tracker_key = f'CatDog_{model_type}'
        if TRAINING_STATUS[tracker_key]:
            return Response({"message": f"CatDog {model_type} is already training."}, status=status.HTTP_409_CONFLICT)

        train_func = train_catdog_qcnn if model_type == 'QCNN' else train_catdog_cnn
        thread = threading.Thread(target=run_training_wrapper, args=(tracker_key, train_func, train_size, is_lab))
        thread.daemon = True
        thread.start()

        return Response({"message": f"CatDog {model_type} training started in background"}, status=status.HTTP_202_ACCEPTED)


class CatDogModelHistoryView(APIView):
    """Returns all trained Cat vs Dog models and their metrics."""
    def get(self, request):
        models = CatDogModelRegistry.objects.all().order_by('-timestamp')
        serializer = CatDogModelRegistrySerializer(models, many=True)
        return Response(serializer.data)


class PredictCatDogView(APIView):
    """
    Receives a Base64 image of a cat or dog and returns
    predictions from both the best CatDog-QCNN and CatDog-CNN models.
    """
    LABELS = ['🐱 Cat', '🐶 Dog']

    def post(self, request):
        image_data = request.data.get('image')
        if not image_data:
            return Response({"error": "No image data provided"}, status=status.HTTP_400_BAD_REQUEST)

        try:
            if "base64," in image_data:
                image_data = image_data.split("base64,")[1]

            img_bytes = base64.b64decode(image_data)
            img = Image.open(io.BytesIO(img_bytes)).convert('RGB')  # Cat/Dog uses RGB
            img = img.resize((64, 64))

            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            img_tensor = transform(img).unsqueeze(0)  # [1, 3, 64, 64]

            results = {}

            for m_type in ['QCNN', 'CNN']:
                best_entry = CatDogModelRegistry.objects.filter(
                    model_type=m_type, is_lab=False
                ).order_by('-accuracy', '-timestamp').first()

                if not best_entry:
                    results[m_type] = {"error": f"CatDog {m_type} not trained yet. Please train the model first."}
                    continue

                try:
                    if m_type == 'QCNN':
                        model = HybridCatDogQCNN(n_qubits=CATDOG_N_QUBITS)
                    else:
                        model = CatDogCNN()

                    model.load_state_dict(_safe_torch_load(best_entry.path))
                    model.eval()

                    start_time = time.time()
                    with torch.no_grad():
                        output = model(img_tensor)
                        probabilities = F.softmax(output, dim=1).numpy()[0]
                    end_time = time.time()

                    predicted_idx = int(probabilities.argmax())
                    results[m_type] = {
                        "prediction": predicted_idx,
                        "label": self.LABELS[predicted_idx],
                        "confidence": float(probabilities.max()),
                        "cat_score": float(probabilities[0]),
                        "dog_score": float(probabilities[1]),
                        "inference_time_ms": round((end_time - start_time) * 1000, 2)
                    }
                except Exception as e:
                    results[m_type] = {"error": f"Error loading model: {str(e)}"}

            return Response(results)

        except Exception as e:
            return Response({"error": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class TrainingProgressView(APIView):
    """
    Returns real-time training progress for all models.
    Polled by the frontend every second during training.
    """
    def get(self, request):
        return Response(tracker.get_all_progress())


class PreviewDatasetView(APIView):
    """
    Accepts a ZIP file, extracts and counts cat/dog images WITHOUT training.
    Fast endpoint used to give the user a preview before they start training.
    """
    parser_classes = [MultiPartParser, FormParser]

    def post(self, request):
        import tempfile, shutil
        from custom_trainer import extract_and_label

        zip_file = request.FILES.get('dataset')
        if not zip_file:
            return Response({'error': 'No file uploaded.'}, status=status.HTTP_400_BAD_REQUEST)
        if not zip_file.name.lower().endswith('.zip'):
            return Response({'error': 'Please upload a .zip file.'}, status=status.HTTP_400_BAD_REQUEST)

        # Save to temp file
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.zip')
        try:
            for chunk in zip_file.chunks():
                tmp.write(chunk)
            tmp.flush()
            tmp_path = tmp.name
        finally:
            tmp.close()

        try:
            samples, extract_dir, stats = extract_and_label(tmp_path)
        except Exception as e:
            import os; os.remove(tmp_path)
            return Response({'error': str(e)}, status=status.HTTP_400_BAD_REQUEST)
        finally:
            import os; 
            try: os.remove(tmp_path)
            except: pass

        # Clean up extracted files (preview only — no training)
        shutil.rmtree(extract_dir, ignore_errors=True)

        if stats['total'] == 0:
            return Response({
                'error': 'No labelled images found. Use folder names (cat/, dog/) or include "cat"/"dog" in filenames.',
                **stats
            }, status=status.HTTP_400_BAD_REQUEST)

        return Response(stats)


class TrainCustomDatasetView(APIView):
    """
    Accepts a ZIP file, extracts cat/dog images, and trains the selected model type.
    The extraction happens synchronously (fast) so stats can be returned immediately.
    Training runs in a background thread.
    """
    parser_classes = [MultiPartParser, FormParser]

    def post(self, request):
        import tempfile, shutil, os
        from custom_trainer import extract_and_label, train_custom

        zip_file   = request.FILES.get('dataset')
        model_type = request.data.get('model_type', 'CNN')
        is_lab     = bool(request.data.get('is_lab', False))

        if not zip_file:
            return Response({'error': 'No zip file provided.'}, status=status.HTTP_400_BAD_REQUEST)
        if not zip_file.name.lower().endswith('.zip'):
            return Response({'error': 'Please upload a .zip file.'}, status=status.HTTP_400_BAD_REQUEST)
        if model_type not in ['QCNN', 'CNN']:
            return Response({'error': 'model_type must be QCNN or CNN.'}, status=status.HTTP_400_BAD_REQUEST)

        tracker_key = f'CatDog_{model_type}'
        if TRAINING_STATUS.get(tracker_key):
            return Response({'error': f'CatDog {model_type} is already training.'}, status=status.HTTP_409_CONFLICT)

        # Save uploaded ZIP to a named temp file
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.zip')
        try:
            for chunk in zip_file.chunks():
                tmp.write(chunk)
            tmp.flush()
            tmp_path = tmp.name
        finally:
            tmp.close()

        # Extract synchronously so we can return stats now
        try:
            samples, extract_dir, stats = extract_and_label(tmp_path)
        except Exception as e:
            try: os.remove(tmp_path)
            except: pass
            return Response({'error': str(e)}, status=status.HTTP_400_BAD_REQUEST)
        finally:
            try: os.remove(tmp_path)
            except: pass

        if stats['total'] == 0:
            shutil.rmtree(extract_dir, ignore_errors=True)
            return Response({
                'error': 'No labelled cat/dog images found in the ZIP. See naming guide.',
                **stats
            }, status=status.HTTP_400_BAD_REQUEST)

        # Start background training thread
        def _run():
            TRAINING_STATUS[tracker_key] = True
            try:
                train_custom(samples, model_type=model_type, is_lab=is_lab)
            except Exception as e:
                print(f'[ERROR] Custom training {model_type} failed: {e}')
                tracker.error_training(tracker_key, str(e))
            finally:
                TRAINING_STATUS[tracker_key] = False
                shutil.rmtree(extract_dir, ignore_errors=True)

        t = threading.Thread(target=_run)
        t.daemon = True
        t.start()

        return Response({
            'message': f'Custom {model_type} training started with {stats["total"]} images.',
            **stats
        }, status=status.HTTP_202_ACCEPTED)


# ─────────────────────────────────────────────────────────────────────────────
# NEW: Face Recognition APIs
# ─────────────────────────────────────────────────────────────────────────────

FACE_UPLOAD_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'faces')
os.makedirs(FACE_UPLOAD_DIR, exist_ok=True)


class RegisterFaceView(APIView):
    """
    Registers a face image with a name.
    Accepts multipart form data with 'name' and 'image' (file or base64).
    """
    parser_classes = [MultiPartParser, FormParser]

    def post(self, request):
        name = request.data.get('name', '').strip()
        if not name:
            return Response({'error': 'Name is required.'}, status=status.HTTP_400_BAD_REQUEST)

        # Create person directory
        person_dir = os.path.join(FACE_UPLOAD_DIR, name.replace(' ', '_').lower())
        os.makedirs(person_dir, exist_ok=True)

        saved_paths = []

        # Handle file uploads
        files = request.FILES.getlist('images')
        if files:
            for f in files:
                filename = f"{name.replace(' ', '_')}_{int(time.time() * 1000)}_{len(saved_paths)}.jpg"
                filepath = os.path.join(person_dir, filename)
                with open(filepath, 'wb') as dest:
                    for chunk in f.chunks():
                        dest.write(chunk)
                saved_paths.append(filepath)

        # Handle base64 image data (from face-api.js face crops)
        base64_images = request.data.getlist('base64_images')
        if not base64_images:
            # Try single key
            b64 = request.data.get('base64_image')
            if b64:
                base64_images = [b64]

        for b64 in (base64_images or []):
            try:
                if 'base64,' in b64:
                    b64 = b64.split('base64,')[1]
                img_bytes = base64.b64decode(b64)
                img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
                filename = f"{name.replace(' ', '_')}_{int(time.time() * 1000)}_{len(saved_paths)}.jpg"
                filepath = os.path.join(person_dir, filename)
                img.save(filepath, 'JPEG', quality=95)
                saved_paths.append(filepath)
            except Exception as e:
                print(f"[RegisterFace] Error processing base64 image: {e}")

        if not saved_paths:
            return Response({'error': 'No valid images provided.'}, status=status.HTTP_400_BAD_REQUEST)

        # Save to database
        for path in saved_paths:
            RegisteredFace.objects.create(name=name, image_path=path)

        # Count total faces for this person
        total_for_person = RegisteredFace.objects.filter(name=name).count()

        return Response({
            'message': f'Registered {len(saved_paths)} face(s) for "{name}".',
            'name': name,
            'images_added': len(saved_paths),
            'total_images': total_for_person,
        }, status=status.HTTP_201_CREATED)


class FaceRegistryView(APIView):
    """Returns all registered face entries, grouped by name."""
    def get(self, request):
        faces = RegisteredFace.objects.all().order_by('name', '-timestamp')
        serializer = RegisteredFaceSerializer(faces, many=True)

        # Group by name
        grouped = {}
        for f in serializer.data:
            n = f['name']
            if n not in grouped:
                grouped[n] = {'name': n, 'count': 0, 'images': []}
            grouped[n]['count'] += 1
            grouped[n]['images'].append(f)

        return Response({
            'people': list(grouped.values()),
            'total_people': len(grouped),
            'total_images': faces.count(),
        })


class DeleteFaceView(APIView):
    """Deletes all face entries for a given name, or a single image by ID."""
    def delete(self, request):
        name = request.data.get('name')
        face_id = request.data.get('id')

        if face_id:
            try:
                face = RegisteredFace.objects.get(id=face_id)
                if os.path.exists(face.image_path):
                    os.remove(face.image_path)
                face.delete()
                return Response({'message': f'Deleted face image #{face_id}.'})
            except RegisteredFace.DoesNotExist:
                return Response({'error': 'Face not found.'}, status=status.HTTP_404_NOT_FOUND)

        if name:
            faces = RegisteredFace.objects.filter(name=name)
            count = faces.count()
            for f in faces:
                if os.path.exists(f.image_path):
                    os.remove(f.image_path)
            faces.delete()
            return Response({'message': f'Deleted {count} images for "{name}".'})

        return Response({'error': 'Provide name or id.'}, status=status.HTTP_400_BAD_REQUEST)


class TrainFaceView(APIView):
    """
    Triggers face recognition model training.
    model_type: 'QCNN' or 'CNN' or 'both'
    """
    def post(self, request):
        model_type = request.data.get('model_type', 'both')

        types_to_train = []
        if model_type in ['CNN', 'both']:
            types_to_train.append('CNN')
        if model_type in ['QCNN', 'both']:
            types_to_train.append('QCNN')

        if not types_to_train:
            return Response({'error': "model_type must be 'CNN', 'QCNN', or 'both'."}, status=status.HTTP_400_BAD_REQUEST)

        # Check if already training
        for t in types_to_train:
            tracker_key = f'Face_{t}'
            if TRAINING_STATUS.get(tracker_key):
                return Response({'error': f'Face {t} is already training.'}, status=status.HTTP_409_CONFLICT)

        started = []
        for t in types_to_train:
            tracker_key = f'Face_{t}'
            train_func = train_face_cnn if t == 'CNN' else train_face_qcnn

            def _run(tk=tracker_key, fn=train_func):
                TRAINING_STATUS[tk] = True
                try:
                    fn()
                except Exception as e:
                    print(f'[ERROR] Face {tk} training failed: {e}')
                    tracker.error_training(tk, str(e))
                finally:
                    TRAINING_STATUS[tk] = False

            thread = threading.Thread(target=_run)
            thread.daemon = True
            thread.start()
            started.append(t)

        return Response({
            'message': f'Face recognition training started for: {", ".join(started)}',
            'models': started,
        }, status=status.HTTP_202_ACCEPTED)


class FaceModelHistoryView(APIView):
    """Returns all trained face recognition models."""
    def get(self, request):
        models = FaceModelRegistry.objects.all().order_by('-timestamp')
        serializer = FaceModelRegistrySerializer(models, many=True)
        return Response(serializer.data)


class PredictFaceView(APIView):
    """
    Receives a Base64 face image and returns predictions from both
    the best Face-QCNN and Face-CNN models.
    """
    def post(self, request):
        image_data = request.data.get('image')
        if not image_data:
            return Response({'error': 'No image data provided'}, status=status.HTTP_400_BAD_REQUEST)

        try:
            if 'base64,' in image_data:
                image_data = image_data.split('base64,')[1]

            img_bytes = base64.b64decode(image_data)
            img = Image.open(io.BytesIO(img_bytes)).convert('L')  # Grayscale
            img = img.resize((64, 64))

            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ])
            img_tensor = transform(img).unsqueeze(0)  # [1, 1, 64, 64]

            results = {}

            for m_type in ['QCNN', 'CNN']:
                # Try up to 5 best models in case of checkpoint mismatches
                candidates = FaceModelRegistry.objects.filter(
                    model_type=m_type, num_classes__gte=2
                ).order_by('-accuracy', '-timestamp')[:5]

                if not candidates:
                    results[m_type] = {'error': f'Face {m_type} not trained yet. Please train first.'}
                    continue

                loaded = False
                for entry in candidates:
                    try:
                        label_map = json.loads(entry.labels_json)
                        idx_to_name = {v: k for k, v in label_map.items()}
                        num_classes = entry.num_classes

                        if m_type == 'QCNN':
                            model = HybridFaceQCNN(n_qubits=FACE_N_QUBITS, num_classes=num_classes)
                        else:
                            model = FaceCNN(num_classes=num_classes)

                        model.load_state_dict(_safe_torch_load(entry.path))
                        model.eval()

                        start_time = time.time()
                        with torch.no_grad():
                            output = model(img_tensor)
                            probabilities = F.softmax(output, dim=1).numpy()[0]
                        end_time = time.time()

                        predicted_idx = int(probabilities.argmax())
                        confidence = float(probabilities.max())

                        # Build per-person scores
                        person_scores = {}
                        for idx, prob in enumerate(probabilities):
                            person_name = idx_to_name.get(idx, f'Unknown_{idx}')
                            person_scores[person_name] = round(float(prob) * 100, 2)

                        results[m_type] = {
                            'prediction': predicted_idx,
                            'predicted_name': idx_to_name.get(predicted_idx, 'Unknown'),
                            'confidence': round(confidence * 100, 2),
                            'person_scores': person_scores,
                            'inference_time_ms': round((end_time - start_time) * 1000, 2),
                            'num_classes': num_classes,
                        }
                        loaded = True
                        break
                    except Exception as e:
                        print(f'[PredictFace] Failed to load {m_type} model (id={entry.id}): {e}')
                        continue

                if not loaded:
                    results[m_type] = {'error': f'Face {m_type}: All saved models failed to load. Please retrain.'}

            return Response(results)

        except Exception as e:
            return Response({'error': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
