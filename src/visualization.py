"""
Explainability and visualization utilities for vehicle classification.
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import cv2
from typing import List, Dict, Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)


class AttentionVisualizer:
    """Visualize attention maps from Vision Transformer models."""
    
    def __init__(self, model, processor):
        """
        Initialize the attention visualizer.
        
        Args:
            model: Trained Vision Transformer model
            processor: Image processor for the model
        """
        self.model = model
        self.processor = processor
        self.model.eval()
    
    def get_attention_maps(self, image: Image.Image) -> torch.Tensor:
        """
        Extract attention maps from the model.
        
        Args:
            image: Input PIL image
            
        Returns:
            Attention maps tensor
        """
        # Process image
        inputs = self.processor(image, return_tensors="pt")
        
        # Forward pass with attention output
        with torch.no_grad():
            outputs = self.model.backbone(
                pixel_values=inputs.pixel_values,
                output_attentions=True
            )
        
        # Get attention maps from the last layer
        attention_maps = outputs.attentions[-1]  # Shape: [batch, heads, seq_len, seq_len]
        
        # Average across attention heads
        attention_maps = attention_maps.mean(dim=1)  # Shape: [batch, seq_len, seq_len]
        
        return attention_maps[0]  # Remove batch dimension
    
    def visualize_attention(
        self,
        image: Image.Image,
        attention_maps: torch.Tensor,
        patch_size: int = 16,
        num_patches: int = 14
    ) -> Tuple[plt.Figure, plt.Axes]:
        """
        Visualize attention maps overlaid on the original image.
        
        Args:
            image: Original PIL image
            attention_maps: Attention maps from the model
            patch_size: Size of each patch
            num_patches: Number of patches per side
            
        Returns:
            Matplotlib figure and axes
        """
        # Convert image to numpy array
        img_array = np.array(image)
        
        # Get CLS token attention (first token)
        cls_attention = attention_maps[0, 1:]  # Skip CLS token itself
        
        # Reshape attention to spatial dimensions
        attention_2d = cls_attention.reshape(num_patches, num_patches)
        
        # Resize attention map to image size
        attention_resized = cv2.resize(
            attention_2d.numpy(),
            (img_array.shape[1], img_array.shape[0]),
            interpolation=cv2.INTER_CUBIC
        )
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(img_array)
        axes[0].set_title("Original Image")
        axes[0].axis('off')
        
        # Attention map
        im1 = axes[1].imshow(attention_resized, cmap='hot', interpolation='nearest')
        axes[1].set_title("Attention Map")
        axes[1].axis('off')
        plt.colorbar(im1, ax=axes[1])
        
        # Overlay
        axes[2].imshow(img_array)
        axes[2].imshow(attention_resized, cmap='hot', alpha=0.6, interpolation='nearest')
        axes[2].set_title("Attention Overlay")
        axes[2].axis('off')
        
        plt.tight_layout()
        return fig, axes


class PredictionAnalyzer:
    """Analyze and visualize model predictions."""
    
    def __init__(self, class_names: List[str]):
        """
        Initialize the prediction analyzer.
        
        Args:
            class_names: List of class names
        """
        self.class_names = class_names
    
    def plot_prediction_confidence(
        self,
        probabilities: List[float],
        title: str = "Prediction Confidence"
    ) -> plt.Figure:
        """
        Plot prediction confidence as a bar chart.
        
        Args:
            probabilities: List of class probabilities
            title: Chart title
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Create bar chart
        bars = ax.bar(self.class_names, probabilities, color='skyblue', edgecolor='navy')
        
        # Add value labels on bars
        for bar, prob in zip(bars, probabilities):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{prob:.2%}', ha='center', va='bottom')
        
        ax.set_ylabel('Confidence')
        ax.set_title(title)
        ax.set_ylim(0, 1)
        
        # Rotate x-axis labels if needed
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        return fig
    
    def plot_prediction_heatmap(
        self,
        predictions: List[Dict[str, float]],
        title: str = "Prediction Heatmap"
    ) -> plt.Figure:
        """
        Plot prediction heatmap for multiple images.
        
        Args:
            predictions: List of prediction dictionaries
            title: Chart title
            
        Returns:
            Matplotlib figure
        """
        # Extract probabilities matrix
        prob_matrix = np.array([pred['probabilities'] for pred in predictions])
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Create heatmap
        sns.heatmap(
            prob_matrix.T,
            xticklabels=[f"Image {i+1}" for i in range(len(predictions))],
            yticklabels=self.class_names,
            annot=True,
            fmt='.2f',
            cmap='YlOrRd',
            ax=ax
        )
        
        ax.set_title(title)
        ax.set_xlabel('Images')
        ax.set_ylabel('Vehicle Classes')
        
        plt.tight_layout()
        return fig


class ModelExplainer:
    """Comprehensive model explanation and visualization."""
    
    def __init__(self, model, processor, class_names: List[str]):
        """
        Initialize the model explainer.
        
        Args:
            model: Trained model
            processor: Image processor
            class_names: List of class names
        """
        self.model = model
        self.processor = processor
        self.class_names = class_names
        self.attention_visualizer = AttentionVisualizer(model, processor)
        self.prediction_analyzer = PredictionAnalyzer(class_names)
    
    def explain_prediction(
        self,
        image: Image.Image,
        save_path: Optional[str] = None
    ) -> Dict[str, Union[plt.Figure, Dict]]:
        """
        Provide comprehensive explanation for a prediction.
        
        Args:
            image: Input image
            save_path: Optional path to save visualization
            
        Returns:
            Dictionary containing explanation results
        """
        # Make prediction
        result = self.model.predict(image, self.class_names)
        
        # Get attention maps
        attention_maps = self.attention_visualizer.get_attention_maps(image)
        
        # Create visualizations
        fig_attention, _ = self.attention_visualizer.visualize_attention(
            image, attention_maps
        )
        
        fig_confidence = self.prediction_analyzer.plot_prediction_confidence(
            result['probabilities'],
            f"Prediction: {result['predicted_label']} ({result['confidence']:.2%})"
        )
        
        # Save if path provided
        if save_path:
            fig_attention.savefig(f"{save_path}_attention.png", dpi=300, bbox_inches='tight')
            fig_confidence.savefig(f"{save_path}_confidence.png", dpi=300, bbox_inches='tight')
        
        return {
            'prediction': result,
            'attention_figure': fig_attention,
            'confidence_figure': fig_confidence,
            'attention_maps': attention_maps
        }
    
    def compare_predictions(
        self,
        images: List[Image.Image],
        save_path: Optional[str] = None
    ) -> Dict[str, Union[plt.Figure, List[Dict]]]:
        """
        Compare predictions across multiple images.
        
        Args:
            images: List of input images
            save_path: Optional path to save visualization
            
        Returns:
            Dictionary containing comparison results
        """
        predictions = []
        
        for image in images:
            result = self.model.predict(image, self.class_names)
            predictions.append(result)
        
        # Create heatmap
        fig_heatmap = self.prediction_analyzer.plot_prediction_heatmap(
            predictions,
            "Prediction Comparison Across Images"
        )
        
        # Save if path provided
        if save_path:
            fig_heatmap.savefig(f"{save_path}_comparison.png", dpi=300, bbox_inches='tight')
        
        return {
            'predictions': predictions,
            'heatmap_figure': fig_heatmap
        }


def create_feature_importance_plot(
    model,
    image: Image.Image,
    class_idx: int,
    patch_size: int = 16
) -> plt.Figure:
    """
    Create feature importance plot using gradient-based methods.
    
    Args:
        model: Trained model
        image: Input image
        class_idx: Class index to analyze
        patch_size: Size of image patches
        
    Returns:
        Matplotlib figure
    """
    model.eval()
    
    # Process image
    inputs = model.processor(image, return_tensors="pt")
    inputs.pixel_values.requires_grad_(True)
    
    # Forward pass
    outputs = model(inputs.pixel_values)
    target_score = outputs[0, class_idx]
    
    # Backward pass
    target_score.backward()
    
    # Get gradients
    gradients = inputs.pixel_values.grad[0].detach().cpu()
    
    # Compute feature importance
    feature_importance = torch.norm(gradients, dim=0)
    
    # Create visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    img_array = np.array(image)
    axes[0].imshow(img_array)
    axes[0].set_title("Original Image")
    axes[0].axis('off')
    
    # Feature importance
    im1 = axes[1].imshow(feature_importance.numpy(), cmap='viridis')
    axes[1].set_title("Feature Importance")
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1])
    
    # Overlay
    axes[2].imshow(img_array)
    axes[2].imshow(feature_importance.numpy(), cmap='viridis', alpha=0.6)
    axes[2].set_title("Feature Importance Overlay")
    axes[2].axis('off')
    
    plt.tight_layout()
    return fig
