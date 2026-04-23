from django.urls import path
from .views import (
    TrainModelView, ModelHistoryView, TrainingStatusView,
    PredictDigitView, LabHistoryView,
    TrainCatDogView, CatDogModelHistoryView, PredictCatDogView,
    TrainingProgressView,
    PreviewDatasetView, TrainCustomDatasetView,
    RegisterFaceView, FaceRegistryView, DeleteFaceView,
    TrainFaceView, FaceModelHistoryView, PredictFaceView,
)

urlpatterns = [
    # MNIST Endpoints
    path('train/', TrainModelView.as_view(), name='train_model'),
    path('models/', ModelHistoryView.as_view(), name='model_history'),
    path('lab-results/', LabHistoryView.as_view(), name='lab_history'),
    path('status/', TrainingStatusView.as_view(), name='training_status'),
    path('predict/', PredictDigitView.as_view(), name='predict_digit'),

    # Cat vs Dog Endpoints
    path('train-catdog/', TrainCatDogView.as_view(), name='train_catdog'),
    path('catdog-models/', CatDogModelHistoryView.as_view(), name='catdog_model_history'),
    path('predict-catdog/', PredictCatDogView.as_view(), name='predict_catdog'),

    # Real-time Training Progress
    path('progress/', TrainingProgressView.as_view(), name='training_progress'),

    # Custom Dataset (ZIP upload)
    path('preview-dataset/', PreviewDatasetView.as_view(), name='preview_dataset'),
    path('train-custom/', TrainCustomDatasetView.as_view(), name='train_custom'),

    # Face Recognition Endpoints
    path('register-face/', RegisterFaceView.as_view(), name='register_face'),
    path('faces/', FaceRegistryView.as_view(), name='face_registry'),
    path('delete-face/', DeleteFaceView.as_view(), name='delete_face'),
    path('train-face/', TrainFaceView.as_view(), name='train_face'),
    path('face-models/', FaceModelHistoryView.as_view(), name='face_model_history'),
    path('predict-face/', PredictFaceView.as_view(), name='predict_face'),
]