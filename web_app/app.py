"""
Streamlit web interface for vehicle type classification.
"""

import streamlit as st
import torch
from PIL import Image
import numpy as np
from pathlib import Path
import logging
from typing import Dict, Any, Optional

# Import our modules
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.models.vehicle_classifier import VehicleClassifier
from src.config import load_config
from src.logging_config import setup_logging
from src.visualization import ModelExplainer

# Configure logging
setup_logging()

logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Vehicle Type Classification",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Class names
VEHICLE_CLASSES = ["Car", "Truck", "Bus", "Motorcycle", "Van"]


@st.cache_resource
def load_model(model_path: Optional[str] = None) -> VehicleClassifier:
    """
    Load the vehicle classification model.
    
    Args:
        model_path: Path to saved model
        
    Returns:
        Loaded model
    """
    try:
        config = load_config()
        model = VehicleClassifier(
            model_name=config.model.model_name,
            num_classes=config.model.num_classes,
            dropout_rate=config.model.dropout_rate,
            freeze_backbone=config.model.freeze_backbone
        )
        
        if model_path and Path(model_path).exists():
            model.load_state_dict(torch.load(model_path, map_location='cpu'))
            logger.info(f"Model loaded from {model_path}")
        else:
            logger.info("Using untrained model")
        
        model.eval()
        return model
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        st.error(f"Error loading model: {e}")
        return None


def predict_vehicle(model: VehicleClassifier, image: Image.Image) -> Dict[str, Any]:
    """
    Make prediction on vehicle image.
    
    Args:
        model: Trained model
        image: Input image
        
    Returns:
        Prediction results
    """
    try:
        result = model.predict(image, VEHICLE_CLASSES)
        return result
    except Exception as e:
        logger.error(f"Error making prediction: {e}")
        return {"error": str(e)}


def main():
    """Main Streamlit application."""
    
    # Title and description
    st.title("🚗 Vehicle Type Classification")
    st.markdown("""
    This application uses state-of-the-art vision transformers to classify vehicle types.
    Upload an image of a vehicle and get instant classification results!
    """)
    
    # Sidebar
    st.sidebar.title("Configuration")
    
    # Model selection
    model_path = st.sidebar.text_input(
        "Model Path (optional)",
        value="models/best_model.pth",
        help="Path to trained model. Leave empty to use untrained model."
    )
    
    # Load model
    with st.spinner("Loading model..."):
        model = load_model(model_path)
    
    if model is None:
        st.error("Failed to load model. Please check the model path.")
        return
    
    # Initialize explainer
    explainer = ModelExplainer(model, model.processor, VEHICLE_CLASSES)
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Upload Vehicle Image")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose an image file",
            type=['jpg', 'jpeg', 'png'],
            help="Upload an image of a vehicle (car, truck, bus, motorcycle, or van)"
        )
        
        # Sample images
        st.subheader("Sample Images")
        sample_images = {
            "Car": "https://images.unsplash.com/photo-1549317331-15d33c1aa477?w=200",
            "Truck": "https://images.unsplash.com/photo-1563720223185-11003d516935?w=200",
            "Bus": "https://images.unsplash.com/photo-1544620347-c4fd4a3d5957?w=200",
            "Motorcycle": "https://images.unsplash.com/photo-1558618666-fcd25c85cd64?w=200",
            "Van": "https://images.unsplash.com/photo-1563013544-824ae1b704d3?w=200"
        }
        
        selected_sample = st.selectbox("Try sample images:", list(sample_images.keys()))
        if st.button("Load Sample Image"):
            st.image(sample_images[selected_sample], caption=f"Sample {selected_sample}")
    
    with col2:
        st.subheader("Classification Results")
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Make prediction
            if st.button("Classify Vehicle", type="primary"):
                with st.spinner("Classifying vehicle..."):
                    result = predict_vehicle(model, image)
                
                if "error" in result:
                    st.error(f"Prediction error: {result['error']}")
                else:
                    # Display results
                    predicted_class = result["predicted_label"]
                    confidence = result["confidence"]
                    
                    st.success(f"**Predicted Vehicle Type:** {predicted_class}")
                    st.info(f"**Confidence:** {confidence:.2%}")
                    
                    # Confidence bar
                    st.progress(confidence)
                    
                    # Detailed probabilities
                    st.subheader("Class Probabilities")
                    probabilities = result["class_probabilities"]
                    
                    for class_name, prob in probabilities.items():
                        col_prob, col_bar = st.columns([2, 3])
                        with col_prob:
                            st.write(f"{class_name}:")
                        with col_bar:
                            st.progress(prob)
                            st.write(f"{prob:.2%}")
                    
                    # Explainability features
                    st.subheader("🔍 Model Explanation")
                    
                    if st.checkbox("Show Attention Visualization"):
                        try:
                            with st.spinner("Generating attention visualization..."):
                                explanation = explainer.explain_prediction(image)
                                
                                st.pyplot(explanation['attention_figure'])
                                st.caption("Attention map showing which parts of the image the model focuses on")
                                
                                st.pyplot(explanation['confidence_figure'])
                                st.caption("Confidence scores for all vehicle classes")
                        except Exception as e:
                            st.warning(f"Could not generate attention visualization: {e}")
                    
                    if st.checkbox("Show Feature Importance"):
                        try:
                            with st.spinner("Computing feature importance..."):
                                from src.visualization import create_feature_importance_plot
                                fig_importance = create_feature_importance_plot(
                                    model, image, result['predicted_class']
                                )
                                st.pyplot(fig_importance)
                                st.caption("Feature importance showing which image regions contribute most to the prediction")
                        except Exception as e:
                            st.warning(f"Could not generate feature importance: {e}")
        
        else:
            st.info("Please upload an image to get started.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    ### About This Application
    
    This vehicle classification system uses:
    - **Vision Transformers (ViT)** for state-of-the-art image classification
    - **Hugging Face Transformers** for pre-trained models
    - **PyTorch** for deep learning
    - **Streamlit** for the web interface
    
    The model can classify vehicles into 5 categories:
    - 🚗 Car
    - 🚛 Truck  
    - 🚌 Bus
    - 🏍️ Motorcycle
    - 🚐 Van
    """)


if __name__ == "__main__":
    main()
