#!/usr/bin/env python3
"""
Command-line interface for vehicle type classification.
"""

import argparse
import sys
from pathlib import Path
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.models.vehicle_classifier import VehicleClassifier, create_synthetic_dataset
from src.config import load_config
from src.logging_config import setup_logging


def train_command(args):
    """Handle training command."""
    from src.train import main as train_main
    
    # Set up arguments for training script
    sys.argv = ["train.py"] + args.remaining_args
    train_main()


def predict_command(args):
    """Handle prediction command."""
    from src.predict import main as predict_main
    
    # Set up arguments for prediction script
    sys.argv = ["predict.py"] + args.remaining_args
    predict_main()


def web_command(args):
    """Handle web app command."""
    import subprocess
    
    cmd = ["streamlit", "run", "web_app/app.py"]
    if args.port:
        cmd.extend(["--server.port", str(args.port)])
    if args.host:
        cmd.extend(["--server.address", args.host])
    
    subprocess.run(cmd)


def test_command(args):
    """Handle testing command."""
    import subprocess
    
    cmd = ["python", "-m", "pytest", "tests/"]
    if args.verbose:
        cmd.append("-v")
    if args.coverage:
        cmd.extend(["--cov=src/", "--cov-report=html"])
    
    subprocess.run(cmd)


def create_data_command(args):
    """Handle synthetic data creation command."""
    config = load_config()
    
    create_synthetic_dataset(
        args.output_dir,
        samples_per_class=args.samples_per_class,
        image_size=tuple(config.data.image_size)
    )
    
    print(f"Synthetic dataset created at {args.output_dir}")


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="Vehicle Type Classification CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s train --create-synthetic --epochs 10
  %(prog)s predict image.jpg --model-path models/final_model.pth
  %(prog)s web --port 8502
  %(prog)s test --coverage
  %(prog)s create-data --samples-per-class 100
        """
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Configuration file path"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train the model")
    train_parser.add_argument("remaining_args", nargs="*", help="Arguments for training")
    train_parser.set_defaults(func=train_command)
    
    # Predict command
    predict_parser = subparsers.add_parser("predict", help="Make predictions")
    predict_parser.add_argument("remaining_args", nargs="*", help="Arguments for prediction")
    predict_parser.set_defaults(func=predict_command)
    
    # Web command
    web_parser = subparsers.add_parser("web", help="Start web interface")
    web_parser.add_argument("--port", type=int, help="Port number")
    web_parser.add_argument("--host", type=str, help="Host address")
    web_parser.set_defaults(func=web_command)
    
    # Test command
    test_parser = subparsers.add_parser("test", help="Run tests")
    test_parser.add_argument("--verbose", action="store_true", help="Verbose output")
    test_parser.add_argument("--coverage", action="store_true", help="Generate coverage report")
    test_parser.set_defaults(func=test_command)
    
    # Create data command
    data_parser = subparsers.add_parser("create-data", help="Create synthetic dataset")
    data_parser.add_argument(
        "--output-dir",
        type=str,
        default="data",
        help="Output directory for synthetic data"
    )
    data_parser.add_argument(
        "--samples-per-class",
        type=int,
        default=20,
        help="Number of samples per class"
    )
    data_parser.set_defaults(func=create_data_command)
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = "DEBUG" if args.verbose else "INFO"
    setup_logging(log_level=log_level)
    
    if not args.command:
        parser.print_help()
        return
    
    # Execute command
    try:
        args.func(args)
    except Exception as e:
        logging.error(f"Error executing command: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
