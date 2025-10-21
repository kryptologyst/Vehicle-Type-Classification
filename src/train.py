"""
Training script for vehicle type classification model.
"""

import argparse
import logging
from pathlib import Path
import torch
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.vehicle_classifier import (
    VehicleClassifier,
    VehicleDataset,
    create_synthetic_dataset,
    train_model
)
from src.config import load_config, save_config
from src.logging_config import setup_logging

logger = logging.getLogger(__name__)


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train vehicle classification model")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Config file path")
    parser.add_argument("--data-dir", type=str, default="data", help="Data directory")
    parser.add_argument("--output-dir", type=str, default="models", help="Output directory")
    parser.add_argument("--create-synthetic", action="store_true", help="Create synthetic dataset")
    parser.add_argument("--samples-per-class", type=int, default=20, help="Samples per class for synthetic data")
    parser.add_argument("--epochs", type=int, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, help="Batch size")
    parser.add_argument("--learning-rate", type=float, help="Learning rate")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.epochs:
        config.training.num_epochs = args.epochs
    if args.batch_size:
        config.training.batch_size = args.batch_size
    if args.learning_rate:
        config.training.learning_rate = args.learning_rate
    
    logger.info("Starting vehicle classification training")
    logger.info(f"Configuration: {config}")
    
    # Create directories
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create synthetic dataset if requested
    if args.create_synthetic:
        logger.info("Creating synthetic dataset...")
        create_synthetic_dataset(
            data_dir,
            samples_per_class=args.samples_per_class,
            image_size=config.data.image_size
        )
    
    # Check if data exists
    if not data_dir.exists():
        logger.error(f"Data directory not found: {data_dir}")
        logger.info("Use --create-synthetic to generate synthetic data")
        return
    
    # Initialize model
    logger.info("Initializing model...")
    model = VehicleClassifier(
        model_name=config.model.model_name,
        num_classes=config.model.num_classes,
        dropout_rate=config.model.dropout_rate,
        freeze_backbone=config.model.freeze_backbone
    )
    
    # Create datasets
    logger.info("Loading datasets...")
    train_dataset = VehicleDataset(
        data_dir / "train",
        model.processor,
        split="train",
        max_samples=config.data.max_samples_per_class
    )
    
    val_dataset = VehicleDataset(
        data_dir / "val",
        model.processor,
        split="val",
        max_samples=config.data.max_samples_per_class
    )
    
    if len(train_dataset) == 0:
        logger.error("No training data found!")
        return
    
    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Validation samples: {len(val_dataset)}")
    
    # Train model
    logger.info("Starting training...")
    trainer = train_model(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        output_dir=output_dir,
        num_epochs=config.training.num_epochs,
        batch_size=config.training.batch_size,
        learning_rate=config.training.learning_rate
    )
    
    # Save final model
    final_model_path = output_dir / "final_model.pth"
    torch.save(model.state_dict(), final_model_path)
    logger.info(f"Final model saved to {final_model_path}")
    
    # Save configuration
    config_path = output_dir / "config.yaml"
    save_config(config, config_path)
    logger.info(f"Configuration saved to {config_path}")
    
    logger.info("Training completed successfully!")


if __name__ == "__main__":
    main()
