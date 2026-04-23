from django.db import models

class ModelRegistry(models.Model):
    MODEL_TYPES = [
        ('QCNN', 'Quantum Convolutional Neural Network'),
        ('CNN', 'Classical Convolutional Neural Network'),
    ]
    
    model_type = models.CharField(max_length=10, choices=MODEL_TYPES)
    accuracy = models.FloatField()
    train_size = models.IntegerField(default=1000) # Added to track data efficiency
    loss = models.FloatField()
    path = models.CharField(max_length=255)
    timestamp = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.model_type} - {self.accuracy}% ({self.timestamp})"

class LabResult(models.Model):
    """Separate registry for Data Efficiency Lab experiments."""
    model_type = models.CharField(max_length=10)
    accuracy = models.FloatField()
    train_size = models.IntegerField()
    path = models.CharField(max_length=255, blank=True, null=True) # Path to the (now deleted) temporary model file
    loss = models.FloatField()
    timestamp = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Lab: {self.model_type} - {self.accuracy}% (Size: {self.train_size})"


class CatDogModelRegistry(models.Model):
    """Registry for Cat vs Dog classification models (QCNN and CNN)."""
    MODEL_TYPES = [
        ('QCNN', 'Hybrid Quantum CNN - Cat/Dog'),
        ('CNN', 'Classical CNN - Cat/Dog'),
    ]

    model_type = models.CharField(max_length=10, choices=MODEL_TYPES)
    accuracy = models.FloatField()
    train_size = models.IntegerField(default=1000)
    loss = models.FloatField()
    path = models.CharField(max_length=255)
    is_lab = models.BooleanField(default=False)
    timestamp = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        tag = "[Lab]" if self.is_lab else "[Main]"
        return f"{tag} CatDog {self.model_type} - {self.accuracy:.2f}% ({self.timestamp})"


class RegisteredFace(models.Model):
    """Stores individual face images uploaded by users for training."""
    name = models.CharField(max_length=100)
    image_path = models.CharField(max_length=500)
    timestamp = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Face: {self.name} ({self.timestamp})"


class FaceModelRegistry(models.Model):
    """Registry for trained face recognition models (QCNN and CNN)."""
    MODEL_TYPES = [
        ('QCNN', 'Hybrid Quantum CNN - Face'),
        ('CNN', 'Classical CNN - Face'),
    ]

    model_type = models.CharField(max_length=10, choices=MODEL_TYPES)
    accuracy = models.FloatField()
    num_classes = models.IntegerField(default=2)
    num_samples = models.IntegerField(default=0)
    loss = models.FloatField()
    path = models.CharField(max_length=255)
    labels_json = models.TextField(default='{}')
    timestamp = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Face {self.model_type} - {self.accuracy:.2f}% ({self.num_classes} people)"