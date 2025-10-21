"""
Prediction script for vehicle type classification.
"""

import argparse
import logging
from pathlib import Path
import torch
from PIL import Image
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.vehicle_classifier import VehicleClassifier
from src.config import load_config
from src.logging_config import setup_logging

logger = logging.getLogger(__name__)


def main():
    """Main prediction function."""
    parser = argparse.ArgumentParser(description="Predict vehicle type from image")
    parser.add_argument("image_path", type=str, help="Path to input image")
    parser.add_argument("--model-path", type=str, default="models/final_model.pth", help="Path to trained model")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Config file path")
    parser.add_argument("--output", type=str, help="Output file for results (JSON)")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging()
    
    # Load configuration
    config = load_config(args.config)
    
    # Check if image exists
    image_path = Path(args.image_path)
    if not image_path.exists():
        logger.error(f"Image not found: {image_path}")
        return
    
    # Load model
    logger.info("Loading model...")
    model = VehicleClassifier(
        model_name=config.model.model_name,
        num_classes=config.model.num_classes,
        dropout_rate=config.model.dropout_rate,
        freeze_backbone=config.model.freeze_backbone
    )
    
    model_path = Path(args.model_path)
    if model_path.exists():
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        logger.info(f"Model loaded from {model_path}")
    else:
        logger.warning(f"Model not found: {model_path}. Using untrained model.")
    
    model.eval()
    
    # Load and process image
    logger.info(f"Processing image: {image_path}")
    image = Image.open(image_path).convert('RGB')
    
    # Make prediction
    class_names = ["Car", "Truck", "Bus", "Motorcycle", "Van"]
    result = model.predict(image, class_names)
    
    # Display results
    print("\n" + "="*50)
    print("🚗 VEHICLE CLASSIFICATION RESULTS")
    print("="*50)
    print(f"Image: {image_path}")
    print(f"Predicted Vehicle Type: {result['predicted_label']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print("\nClass Probabilities:")
    for class_name, prob in result['class_probabilities'].items():
        print(f"  {class_name}: {prob:.2%}")
    print("="*50)
    
    # Save results if output file specified
    if args.output:
        import json
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Add image path to result
        result['image_path'] = str(image_path)
        
        with open(output_path, 'w') as f:
            json.dump(result, f, indent=2)
        
        logger.info(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
