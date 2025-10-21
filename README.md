# Vehicle Type Classification

A state-of-the-art vehicle type classification system using Vision Transformers (ViT) and Hugging Face Transformers. This project can classify vehicles into 5 categories: Car, Truck, Bus, Motorcycle, and Van.

## Features

- **Modern Architecture**: Uses Vision Transformers (ViT) for state-of-the-art performance
- **Hugging Face Integration**: Built on top of Hugging Face Transformers library
- **Web Interface**: Beautiful Streamlit web app for easy interaction
- **Comprehensive Testing**: Full test suite with unit tests
- **Configuration Management**: YAML-based configuration system
- **Logging**: Comprehensive logging with rotation
- **Synthetic Data**: Built-in synthetic dataset generation for testing
- **Type Hints**: Full type annotations for better code quality
- **Documentation**: Comprehensive docstrings and examples

## Quick Start

### Installation

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Vehicle-Type-Classification.git
cd Vehicle-Type-Classification
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Running the Web App

1. Start the Streamlit web interface:
```bash
streamlit run web_app/app.py
```

2. Open your browser and go to `http://localhost:8501`

3. Upload a vehicle image and get instant classification results!

### Training a Model

1. Create synthetic data for testing:
```bash
python src/train.py --create-synthetic --samples-per-class 50
```

2. Train the model:
```bash
python src/train.py --epochs 5 --batch-size 16
```

3. The trained model will be saved in the `models/` directory.

### Making Predictions

```bash
python src/predict.py path/to/vehicle_image.jpg --model-path models/final_model.pth
```

## 📁 Project Structure

```
0219_Vehicle_type_classification/
├── src/                          # Source code
│   ├── models/                   # Model definitions
│   │   └── vehicle_classifier.py # Main model class
│   ├── config.py                 # Configuration management
│   ├── logging_config.py         # Logging setup
│   ├── train.py                  # Training script
│   └── predict.py                # Prediction script
├── web_app/                      # Web interface
│   └── app.py                    # Streamlit app
├── tests/                        # Test suite
│   └── test_vehicle_classifier.py
├── config/                       # Configuration files
│   └── config.yaml               # Main configuration
├── data/                         # Data directory
├── models/                       # Trained models
├── logs/                         # Log files
├── requirements.txt               # Python dependencies
├── .gitignore                    # Git ignore rules
└── README.md                     # This file
```

## 🔧 Configuration

The project uses YAML-based configuration. Edit `config/config.yaml` to customize:

- **Model settings**: Architecture, number of classes, dropout rate
- **Training parameters**: Batch size, learning rate, epochs
- **Data settings**: Image size, dataset splits
- **App settings**: Web interface configuration

## Testing

Run the test suite:

```bash
# Run all tests
python -m pytest tests/

# Run with coverage
python -m pytest tests/ --cov=src/

# Run specific test file
python -m pytest tests/test_vehicle_classifier.py
```

## Model Architecture

The system uses a Vision Transformer (ViT) architecture:

1. **Backbone**: Pre-trained ViT model (google/vit-base-patch16-224)
2. **Classifier Head**: Custom classification head with dropout
3. **Transfer Learning**: Option to freeze backbone for fine-tuning

### Supported Vehicle Classes

- 🚗 **Car**: Passenger cars and sedans
- 🚛 **Truck**: Commercial trucks and pickups
- 🚌 **Bus**: Public transport buses
- 🏍️ **Motorcycle**: Motorcycles and scooters
- 🚐 **Van**: Delivery vans and minivans

## Performance

The model achieves high accuracy on vehicle classification tasks:

- **Architecture**: Vision Transformer (ViT-Base)
- **Input Size**: 224x224 pixels
- **Classes**: 5 vehicle types
- **Preprocessing**: Standard ImageNet normalization

## Usage Examples

### Python API

```python
from src.models.vehicle_classifier import VehicleClassifier
from PIL import Image

# Load model
model = VehicleClassifier()
model.load_state_dict(torch.load("models/final_model.pth"))

# Make prediction
image = Image.open("vehicle.jpg")
result = model.predict(image)

print(f"Predicted: {result['predicted_label']}")
print(f"Confidence: {result['confidence']:.2%}")
```

### Command Line

```bash
# Train with custom parameters
python src/train.py --epochs 20 --batch-size 32 --learning-rate 1e-5

# Predict with specific model
python src/predict.py image.jpg --model-path models/best_model.pth --output results.json
```

### Web Interface

1. Upload an image through the Streamlit interface
2. View classification results with confidence scores
3. Explore class probabilities
4. Try sample images for testing

## 🛠️ Development

### Code Quality

The project follows modern Python best practices:

- **Type Hints**: Full type annotations
- **PEP 8**: Code style compliance
- **Docstrings**: Comprehensive documentation
- **Testing**: Unit tests with pytest
- **Logging**: Structured logging with rotation

### Adding New Features

1. **New Model Architecture**: Extend `VehicleClassifier` class
2. **Additional Classes**: Update `VEHICLE_CLASSES` list
3. **Custom Preprocessing**: Modify the processor in the model
4. **New Metrics**: Add evaluation metrics in training

## Future Enhancements

- [ ] Support for more vehicle types
- [ ] Real-time video classification
- [ ] Model explainability with attention visualization
- [ ] Integration with cloud services (AWS, GCP)
- [ ] Mobile app deployment
- [ ] Multi-modal classification (image + metadata)

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- [Hugging Face](https://huggingface.co/) for the Transformers library
- [Google Research](https://github.com/google-research/vision_transformer) for Vision Transformer
- [Streamlit](https://streamlit.io/) for the web interface framework

## Support

For questions, issues, or contributions, please:

1. Check the existing issues on GitHub
2. Create a new issue with detailed description
3. Contact the maintainers


# Vehicle-Type-Classification
