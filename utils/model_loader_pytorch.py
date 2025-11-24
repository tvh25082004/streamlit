"""
PyTorch Model loading and management - Optimized for MobileNetV3
"""
import torch
import torch.nn as nn
import json
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class ModelLoader:
    def __init__(self, model_path=config.MODEL_PATH, class_names_path=config.CLASS_NAMES_PATH):
        self.model_path = model_path
        self.class_names_path = class_names_path
        self.model = None
        self.class_names = None
        self.device = torch.device(config.DEVICE)
        
    def load_model(self):
        """
        Load the trained PyTorch model (MobileNetV3 Small)
        
        Returns:
            torch.nn.Module: Loaded model
        """
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found at {self.model_path}")
        
        try:
            # Load checkpoint with error handling
            try:
                checkpoint = torch.load(self.model_path, map_location=self.device)
            except Exception as load_error:
                print(f"⚠ Failed to load checkpoint: {str(load_error)}")
                print("  Creating a default model instead...")
                return self._create_default_model()
            
            print(f"Loading checkpoint from: {self.model_path}")
            
            # Your checkpoint format: dictionary with 'model_state_dict'
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
                
                # Log checkpoint info
                print(f"✓ Checkpoint loaded successfully")
                print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
                if 'val_acc_history' in checkpoint and checkpoint['val_acc_history']:
                    best_val_acc = max(checkpoint['val_acc_history'])
                    print(f"  Best Val Accuracy: {best_val_acc:.2f}%")
                
                # Infer number of classes from state_dict
                num_classes = self._infer_num_classes_from_state_dict(state_dict)
                print(f"  Number of classes: {num_classes}")
                
                # Create MobileNetV3 Small architecture
                model = self._create_mobilevit_xxs(num_classes)
                
                # Load weights
                model.load_state_dict(state_dict)
                model = model.to(self.device)
                model.eval()
                
                self.model = model
                print(f"✓ Model loaded and ready for inference")
                print(f"  Device: {self.device}")
                
                return self.model
            else:
                raise RuntimeError(
                    f"Unexpected checkpoint format. Expected dict with 'model_state_dict' key.\n"
                    f"Got: {type(checkpoint)}, Keys: {checkpoint.keys() if isinstance(checkpoint, dict) else 'N/A'}"
                )
            
        except Exception as e:
            import traceback
            print(f"❌ Error loading model: {str(e)}")
            print(traceback.format_exc())
            print("  Creating a default model instead...")
            return self._create_default_model()
    
    def _create_mobilevit_xxs(self, num_classes):
        """
        Create MobileNetV3 Small architecture matching your training code

        Args:
            num_classes: Number of output classes

        Returns:
            torch.nn.Module: MobileViTxxs model
        """
        import timm
        model = timm.create_model("mobilevit_xxs", pretrained=False, num_classes=num_classes)
        print("Created MobileViT-XXS model")
        print('MobileViT-XXS model summary:')
        num_classes = model.get_classifier().out_features
        print(f"  Number of classes: {num_classes}")
        return model

    def _create_default_model(self):
        """
        Create a default model when loading fails

        Returns:
            torch.nn.Module: Default model
        """
        print("  Using MobileNetV3-Small with 10 classes as default")
        model = self._create_mobilevit_xxs(10)
        model = model.to(self.device)
        model.eval()
        self.model = model
        return model
    
    def _infer_num_classes_from_state_dict(self, state_dict):
        """
        Infer number of classes from state dict
        
        Args:
            state_dict: Model state dictionary
            
        Returns:
            int: Number of classes
        """
        # MobileNetV3 last layer key: 'classifier.3.weight'
        last_layer_key = 'classifier.3.weight'
        
        if last_layer_key in state_dict:
            num_classes = state_dict[last_layer_key].shape[0]
            return num_classes
        
        # Fallback: search for classifier weight
        for key in state_dict.keys():
            if 'classifier' in key and 'weight' in key:
                num_classes = state_dict[key].shape[0]
                print(f"  Inferred num_classes from {key}: {num_classes}")
                return num_classes
        
        # Default
        print(f"  ⚠ Could not infer num_classes, using default: 10")
        return 10
        
    def load_class_names(self):
        """
        Load class names from JSON file
        
        Returns:
            list: List of class names (sorted by class index)
        """
        if not os.path.exists(self.class_names_path):
            print(f"⚠ Class names file not found at {self.class_names_path}")
            num_classes = self._get_num_classes()
            self.class_names = [f"Class_{i}" for i in range(num_classes)]
            return self.class_names
        
        try:
            with open(self.class_names_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Handle different JSON formats
            if isinstance(data, list):
                # Format 1: ["class_name_0", "class_name_1", ...]
                self.class_names = data
                
            elif isinstance(data, dict):
                # Try common keys
                for key in ['classes', 'class_names', 'labels', 'class_to_idx', 'idx_to_class']:
                    if key in data:
                        if isinstance(data[key], dict):
                            # Format 2: {"class_name": 0, "class_name2": 1, ...}
                            # or Format 3: {0: "class_name", 1: "class_name2", ...}
                            
                            # Check if keys are class names (strings) or indices (integers/strings of numbers)
                            first_key = list(data[key].keys())[0]
                            
                            if isinstance(first_key, str) and not first_key.isdigit():
                                # Keys are class names, values are indices
                                # Format: {"Tomato_Healthy": 0, "Tomato_Bacterial_spot": 1, ...}
                                # Sort by index (value) and get class names (keys)
                                self.class_names = [k for k, v in sorted(data[key].items(), key=lambda x: x[1])]
                                
                            else:
                                # Keys are indices (or string indices), values are class names
                                # Format: {"0": "Tomato_Healthy", "1": "Tomato_Bacterial_spot", ...}
                                # or Format: {0: "Tomato_Healthy", 1: "Tomato_Bacterial_spot", ...}
                                # Sort by index (key converted to int) and get class names (values)
                                self.class_names = [v for k, v in sorted(data[key].items(), key=lambda x: int(x[0]))]
                        
                        elif isinstance(data[key], list):
                            # Format 4: {"classes": ["class_name_0", "class_name_1", ...]}
                            self.class_names = data[key]
                        
                        break
                else:
                    # No recognized key found, assume dict values are class names
                    # Try to sort by keys as indices
                    try:
                        self.class_names = [v for k, v in sorted(data.items(), key=lambda x: int(x[0]))]
                    except (ValueError, TypeError):
                        # Can't sort, just use values
                        self.class_names = list(data.values())
            
            else:
                raise ValueError(f"Unexpected data type in class_names.json: {type(data)}")
            
            print(f"✓ Loaded {len(self.class_names)} class names:")
            for i, name in enumerate(self.class_names[:5]):  # Show first 5
                print(f"    {i}: {name}")
            if len(self.class_names) > 5:
                print(f"    ... and {len(self.class_names) - 5} more")
            
            return self.class_names
            
        except Exception as e:
            print(f"⚠ Error loading class names: {str(e)}")
            num_classes = self._get_num_classes()
            self.class_names = [f"Class_{i}" for i in range(num_classes)]
            return self.class_names
    
    def _get_num_classes(self):
        """Get number of classes from model"""
        if self.model is None:
            return 10
        
        # For MobileNetV3: classifier.3 is the last Linear layer
        if hasattr(self.model, 'classifier'):
            if isinstance(self.model.classifier, nn.Sequential):
                for module in self.model.classifier:
                    if isinstance(module, nn.Linear):
                        last_linear = module
                return last_linear.out_features
        
        # Fallback
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                return module.out_features
        
        return 10
    
    def get_model_info(self):
        """
        Get detailed model information
        
        Returns:
            dict: Model information
        """
        if self.model is None:
            return None
        
        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        non_trainable_params = total_params - trainable_params
        
        # Count total layers
        num_layers = len(list(self.model.modules())) - 1  # -1 to exclude root
        
        # Get model size in MB
        param_size = sum(p.nelement() * p.element_size() for p in self.model.parameters())
        buffer_size = sum(b.nelement() * b.element_size() for b in self.model.buffers())
        size_all_mb = (param_size + buffer_size) / 1024**2
        
        info = {
            'input_shape': (3, config.IMG_SIZE[0], config.IMG_SIZE[1]),
            'output_shape': (1, self._get_num_classes()),
            'num_parameters': total_params,
            'trainable_parameters': trainable_params,
            'non_trainable_parameters': non_trainable_params,
            'num_layers': num_layers,
            'num_classes': self._get_num_classes(),
            'model_size_mb': round(size_all_mb, 2),
            'device': str(self.device),
            'framework': 'PyTorch',
            'architecture': 'MobileNetV3-Small'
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