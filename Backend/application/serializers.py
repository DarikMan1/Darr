from rest_framework import serializers
from .models import ModelRegistry, LabResult, CatDogModelRegistry, RegisteredFace, FaceModelRegistry

class ModelRegistrySerializer(serializers.ModelSerializer):
    class Meta:
        model = ModelRegistry
        fields = '__all__'

class LabResultSerializer(serializers.ModelSerializer):
    class Meta:
        model = LabResult
        fields = '__all__'

class CatDogModelRegistrySerializer(serializers.ModelSerializer):
    class Meta:
        model = CatDogModelRegistry
        fields = '__all__'

class RegisteredFaceSerializer(serializers.ModelSerializer):
    class Meta:
        model = RegisteredFace
        fields = '__all__'

class FaceModelRegistrySerializer(serializers.ModelSerializer):
    class Meta:
        model = FaceModelRegistry
        fields = '__all__'