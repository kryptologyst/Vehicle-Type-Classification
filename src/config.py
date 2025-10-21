"""
Configuration management for vehicle classification project.
"""

import yaml
import json
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
import logging

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuration for the vehicle classification model."""
    model_name: str = "google/vit-base-patch16-224"
    num_classes: int = 5
    dropout_rate: float = 0.1
    freeze_backbone: bool = False


@dataclass
class TrainingConfig:
    """Configuration for model training."""
    batch_size: int = 16
    learning_rate: float = 2e-5
    num_epochs: int = 10
    warmup_steps: int = 500
    weight_decay: float = 0.01
    early_stopping_patience: int = 3


@dataclass
class DataConfig:
    """Configuration for data processing."""
    image_size: tuple = (224, 224)
    max_samples_per_class: int = 20
    train_split: float = 0.7
    val_split: float = 0.15
    test_split: float = 0.15


@dataclass
class AppConfig:
    """Configuration for the web application."""
    host: str = "localhost"
    port: int = 8501
    debug: bool = False
    title: str = "Vehicle Type Classification"
    description: str = "Classify vehicle types using state-of-the-art vision transformers"


@dataclass
class Config:
    """Main configuration class."""
    model: ModelConfig
    training: TrainingConfig
    data: DataConfig
    app: AppConfig
    
    # Paths
    data_dir: str = "data"
    models_dir: str = "models"
    logs_dir: str = "logs"
    
    @classmethod
    def from_yaml(cls, config_path: str) -> "Config":
        """Load configuration from YAML file."""
        config_path = Path(config_path)
        if not config_path.exists():
            logger.warning(f"Config file not found: {config_path}. Using defaults.")
            return cls.default()
        
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        return cls.from_dict(config_dict)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "Config":
        """Create configuration from dictionary."""
        return cls(
            model=ModelConfig(**config_dict.get("model", {})),
            training=TrainingConfig(**config_dict.get("training", {})),
            data=DataConfig(**config_dict.get("data", {})),
            app=AppConfig(**config_dict.get("app", {})),
            data_dir=config_dict.get("data_dir", "data"),
            models_dir=config_dict.get("models_dir", "models"),
            logs_dir=config_dict.get("logs_dir", "logs")
        )
    
    @classmethod
    def default(cls) -> "Config":
        """Create default configuration."""
        return cls(
            model=ModelConfig(),
            training=TrainingConfig(),
            data=DataConfig(),
            app=AppConfig()
        )
    
    def to_yaml(self, config_path: str) -> None:
        """Save configuration to YAML file."""
        config_path = Path(config_path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        config_dict = asdict(self)
        with open(config_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)


def load_config(config_path: Optional[str] = None) -> Config:
    """
    Load configuration from file or use defaults.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration object
    """
    if config_path is None:
        config_path = "config/config.yaml"
    
    return Config.from_yaml(config_path)


def save_config(config: Config, config_path: str) -> None:
    """
    Save configuration to file.
    
    Args:
        config: Configuration object
        config_path: Path to save configuration
    """
    config.to_yaml(config_path)
