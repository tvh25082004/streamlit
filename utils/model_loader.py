"""
Model loading and management
"""
import tensorflow as tf
import json
import os
import sys

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class ModelLoader:
    def __init__(self, model_path=config.MODEL_PATH, class_names_path=config.CLASS_NAMES_PATH):
        self.model_path = model_path
        self.class_names_path = class_names_path
        self.model = None
        self.class_names = None
        
    def load_model(self):
        """
        Load the trained model
        
        Returns:
            tf.keras.Model: Loaded model
        """
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found at {self.model_path}")
        
        try:
            # Disable GPU warnings
            os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
            
            # Load model
            self.model = tf.keras.models.load_model(self.model_path, compile=False)
            print(f"✓ Model loaded successfully from {self.model_path}")
            print(f"  Model input shape: {self.model.input_shape}")
            print(f"  Model output shape: {self.model.output_shape}")
            
            return self.model
        except Exception as e:
            raise RuntimeError(f"Error loading model: {str(e)}")
    
    def load_class_names(self):
        """
        Load class names from JSON file
        
        Returns:
            list: List of class names
        """
        if not os.path.exists(self.class_names_path):
            print(f"⚠ Class names file not found at {self.class_names_path}")
            print("  Using default class indices instead")
            # If file doesn't exist, generate default names
            if self.model:
                num_classes = self.model.output_shape[-1]
                self.class_names = [f"Class_{i}" for i in range(num_classes)]
            return self.class_names
        
        try:
            with open(self.class_names_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            # Support different JSON formats
            if isinstance(data, list):
                self.class_names = data
            elif isinstance(data, dict):
                # Try common keys
                for key in ['classes', 'class_names', 'labels']:
                    if key in data:
                        self.class_names = data[key]
                        break
                else:
                    # Use values if keys are indices
                    self.class_names = list(data.values())
            
            print(f"✓ Loaded {len(self.class_names)} class names")
            return self.class_names
            
        except Exception as e:
            print(f"⚠ Error loading class names: {str(e)}")
            # Fallback to default names
            if self.model:
                num_classes = self.model.output_shape[-1]
                self.class_names = [f"Class_{i}" for i in range(num_classes)]
            return self.class_names
    
    def get_model_info(self):
        """
        Get detailed model information
        
        Returns:
            dict: Model information
        """
        if self.model is None:
            return None
        
        info = {
            'input_shape': self.model.input_shape,
            'output_shape': self.model.output_shape,
            'num_parameters': self.model.count_params(),
            'num_layers': len(self.model.layers),
            'num_classes': self.model.output_shape[-1] if self.model.output_shape else None
        }
        
        return info
    
    def initialize(self):
        """
        Initialize model and class names
        
        Returns:
            tuple: (model, class_names)
        """
        self.load_model()
        self.load_class_names()
        return self.model, self.class_names
    
print(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))