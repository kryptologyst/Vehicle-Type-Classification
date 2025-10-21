"""
Unit tests for vehicle classification project.
"""

import unittest
import torch
import tempfile
from pathlib import Path
import sys
import numpy as np
from PIL import Image

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.vehicle_classifier import (
    VehicleClassifier,
    VehicleDataset,
    create_synthetic_dataset
)
from src.config import Config, ModelConfig, TrainingConfig, DataConfig, AppConfig


class TestVehicleClassifier(unittest.TestCase):
    """Test cases for VehicleClassifier."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.model = VehicleClassifier(
            model_name="google/vit-base-patch16-224",
            num_classes=5,
            dropout_rate=0.1,
            freeze_backbone=False
        )
        self.class_names = ["Car", "Truck", "Bus", "Motorcycle", "Van"]
    
    def test_model_initialization(self):
        """Test model initialization."""
        self.assertIsInstance(self.model, VehicleClassifier)
        self.assertEqual(self.model.num_classes, 5)
        self.assertEqual(self.model.dropout_rate, 0.1)
        self.assertFalse(self.model.freeze_backbone)
    
    def test_forward_pass(self):
        """Test forward pass through the model."""
        # Create dummy input
        batch_size = 2
        input_tensor = torch.randn(batch_size, 3, 224, 224)
        
        # Forward pass
        output = self.model(input_tensor)
        
        # Check output shape
        self.assertEqual(output.shape, (batch_size, 5))
        self.assertIsInstance(output, torch.Tensor)
    
    def test_predict_with_pil_image(self):
        """Test prediction with PIL Image."""
        # Create dummy image
        image = Image.new('RGB', (224, 224), color='red')
        
        # Make prediction
        result = self.model.predict(image, self.class_names)
        
        # Check result structure
        self.assertIn('predicted_class', result)
        self.assertIn('confidence', result)
        self.assertIn('predicted_label', result)
        self.assertIn('class_probabilities', result)
        
        # Check predicted class is valid
        self.assertIn(result['predicted_class'], range(5))
        self.assertIn(result['predicted_label'], self.class_names)
        
        # Check confidence is between 0 and 1
        self.assertGreaterEqual(result['confidence'], 0)
        self.assertLessEqual(result['confidence'], 1)
    
    def test_predict_with_image_path(self):
        """Test prediction with image path."""
        # Create temporary image file
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            image = Image.new('RGB', (224, 224), color='blue')
            image.save(tmp.name)
            
            # Make prediction
            result = self.model.predict(tmp.name, self.class_names)
            
            # Check result structure
            self.assertIn('predicted_class', result)
            self.assertIn('confidence', result)
            
            # Clean up
            Path(tmp.name).unlink()


class TestVehicleDataset(unittest.TestCase):
    """Test cases for VehicleDataset."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.data_dir = Path(self.temp_dir)
        
        # Create synthetic dataset structure
        create_synthetic_dataset(
            self.data_dir,
            samples_per_class=5,
            image_size=(224, 224)
        )
        
        # Create processor
        from transformers import AutoImageProcessor
        self.processor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224")
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_dataset_initialization(self):
        """Test dataset initialization."""
        dataset = VehicleDataset(
            self.data_dir / "train",
            self.processor,
            split="train"
        )
        
        self.assertIsInstance(dataset, VehicleDataset)
        self.assertGreater(len(dataset), 0)
    
    def test_dataset_getitem(self):
        """Test dataset item retrieval."""
        dataset = VehicleDataset(
            self.data_dir / "train",
            self.processor,
            split="train"
        )
        
        # Get first item
        item = dataset[0]
        
        # Check item structure
        self.assertIn('pixel_values', item)
        self.assertIn('labels', item)
        
        # Check tensor shapes
        self.assertEqual(item['pixel_values'].shape, (3, 224, 224))
        self.assertIsInstance(item['labels'], torch.Tensor)
        self.assertEqual(item['labels'].item(), 0)  # First class
    
    def test_dataset_length(self):
        """Test dataset length."""
        dataset = VehicleDataset(
            self.data_dir / "train",
            self.processor,
            split="train"
        )
        
        self.assertGreater(len(dataset), 0)
        self.assertLessEqual(len(dataset), 25)  # 5 classes * 5 samples max


class TestConfig(unittest.TestCase):
    """Test cases for configuration management."""
    
    def test_default_config(self):
        """Test default configuration creation."""
        config = Config.default()
        
        self.assertIsInstance(config.model, ModelConfig)
        self.assertIsInstance(config.training, TrainingConfig)
        self.assertIsInstance(config.data, DataConfig)
        self.assertIsInstance(config.app, AppConfig)
    
    def test_config_from_dict(self):
        """Test configuration creation from dictionary."""
        config_dict = {
            "model": {
                "model_name": "test-model",
                "num_classes": 3
            },
            "training": {
                "batch_size": 32
            }
        }
        
        config = Config.from_dict(config_dict)
        
        self.assertEqual(config.model.model_name, "test-model")
        self.assertEqual(config.model.num_classes, 3)
        self.assertEqual(config.training.batch_size, 32)
    
    def test_config_serialization(self):
        """Test configuration serialization."""
        config = Config.default()
        
        # Test to_dict
        config_dict = config.to_dict()
        self.assertIsInstance(config_dict, dict)
        self.assertIn('model', config_dict)
        self.assertIn('training', config_dict)
        
        # Test round-trip
        config_restored = Config.from_dict(config_dict)
        self.assertEqual(config.model.model_name, config_restored.model.model_name)
        self.assertEqual(config.training.batch_size, config_restored.training.batch_size)


class TestSyntheticDataset(unittest.TestCase):
    """Test cases for synthetic dataset creation."""
    
    def test_create_synthetic_dataset(self):
        """Test synthetic dataset creation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            
            # Create synthetic dataset
            create_synthetic_dataset(
                data_dir,
                samples_per_class=3,
                image_size=(224, 224)
            )
            
            # Check directory structure
            for split in ["train", "val", "test"]:
                split_dir = data_dir / split
                self.assertTrue(split_dir.exists())
                
                for class_name in ["Car", "Truck", "Bus", "Motorcycle", "Van"]:
                    class_dir = split_dir / class_name
                    self.assertTrue(class_dir.exists())
                    
                    # Check images exist
                    images = list(class_dir.glob("*.jpg"))
                    self.assertGreater(len(images), 0)
                    
                    # Check image properties
                    for img_path in images:
                        img = Image.open(img_path)
                        self.assertEqual(img.size, (224, 224))
                        self.assertEqual(img.mode, "RGB")


if __name__ == '__main__':
    unittest.main()
