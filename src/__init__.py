"""
Vehicle Type Classification Package

A modern, state-of-the-art vehicle type classification system using
Vision Transformers and Hugging Face Transformers.
"""

__version__ = "1.0.0"
__author__ = "AI Assistant"
__email__ = "ai@example.com"

from .models.vehicle_classifier import VehicleClassifier, VehicleDataset, create_synthetic_dataset
from .config import Config, ModelConfig, TrainingConfig, DataConfig, AppConfig, load_config, save_config
from .logging_config import setup_logging, LoggerMixin

__all__ = [
    "VehicleClassifier",
    "VehicleDataset", 
    "create_synthetic_dataset",
    "Config",
    "ModelConfig",
    "TrainingConfig",
    "DataConfig",
    "AppConfig",
    "load_config",
    "save_config",
    "setup_logging",
    "LoggerMixin"
]
