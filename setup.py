#!/usr/bin/env python3
"""
Setup script for vehicle type classification project.
"""

import subprocess
import sys
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_command(cmd: str, description: str) -> bool:
    """Run a command and return success status."""
    logger.info(f"Running: {description}")
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        logger.info(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"✗ {description} failed: {e}")
        logger.error(f"Error output: {e.stderr}")
        return False


def main():
    """Main setup function."""
    logger.info("🚗 Setting up Vehicle Type Classification Project")
    
    # Check Python version
    if sys.version_info < (3, 8):
        logger.error("Python 3.8 or higher is required")
        sys.exit(1)
    
    logger.info(f"✓ Python version: {sys.version}")
    
    # Install requirements
    if not run_command("pip install -r requirements.txt", "Installing Python dependencies"):
        logger.error("Failed to install dependencies")
        sys.exit(1)
    
    # Create necessary directories
    directories = ["data", "models", "logs", "config"]
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        logger.info(f"✓ Created directory: {directory}")
    
    # Create synthetic dataset for testing
    logger.info("Creating synthetic dataset for testing...")
    if not run_command(
        "python cli.py create-data --samples-per-class 10",
        "Creating synthetic dataset"
    ):
        logger.warning("Failed to create synthetic dataset, but continuing...")
    
    # Run tests
    logger.info("Running tests...")
    if not run_command("python cli.py test", "Running test suite"):
        logger.warning("Some tests failed, but continuing...")
    
    logger.info("🎉 Setup completed successfully!")
    logger.info("\nNext steps:")
    logger.info("1. Start the web app: python cli.py web")
    logger.info("2. Train a model: python cli.py train --create-synthetic --epochs 5")
    logger.info("3. Make predictions: python cli.py predict path/to/image.jpg")
    logger.info("4. Run tests: python cli.py test")


if __name__ == "__main__":
    main()
