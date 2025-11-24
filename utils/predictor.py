"""
Prediction logic for PyTorch models
"""
import numpy as np
import os
import sys
import torch
import torch.nn.functional as F
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class DiseasePredictor:
    def __init__(self, model, class_names):
        self.model = model
        self.class_names = class_names
        self.confidence_threshold = config.CONFIDENCE_THRESHOLD
        self.device = torch.device(config.DEVICE)
    
    def predict(self, preprocessed_image):
        """
        Make prediction on preprocessed image
        
        Args:
            preprocessed_image: Preprocessed image tensor (numpy array)
            
        Returns:
            dict: Prediction results
        """
        # Convert to tensor if numpy array
        if isinstance(preprocessed_image, np.ndarray):
            # Expect shape (1, H, W, C) from image processor
            # Convert to (1, C, H, W) for PyTorch
            image_tensor = torch.from_numpy(preprocessed_image).float()
            if image_tensor.dim() == 4 and image_tensor.shape[-1] == 3:
                image_tensor = image_tensor.permute(0, 3, 1, 2)
        else:
            image_tensor = preprocessed_image
        
        # Move to device
        image_tensor = image_tensor.to(self.device)
        
        # Make prediction
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)
            probabilities = probabilities.cpu().numpy()[0]
        
        # Get top predictions
        top_k_indices = np.argsort(probabilities)[::-1][:config.TOP_K_PREDICTIONS]
        
        results = {
            'all_probabilities': probabilities.tolist(),
            'predicted_class_idx': int(np.argmax(probabilities)),
            'predicted_class_name': self.class_names[np.argmax(probabilities)],
            'confidence': float(np.max(probabilities)),
            'top_predictions': []
        }
        
        # Add top K predictions
        for idx in top_k_indices:
            results['top_predictions'].append({
                'class_idx': int(idx),
                'class_name': self.class_names[idx],
                'probability': float(probabilities[idx])
            })
        
        # Determine if confident
        results['is_confident'] = results['confidence'] >= self.confidence_threshold
        
        # Add interpretation
        results['interpretation'] = self._interpret_prediction(results)
        
        return results
    
    def _interpret_prediction(self, results):
        """
        Interpret prediction results
        
        Args:
            results: Prediction results dictionary
            
        Returns:
            str: Human-readable interpretation
        """
        confidence = results['confidence']
        class_name = results['predicted_class_name']
        
        if confidence >= 0.9:
            certainty = "rất chắc chắn"
        elif confidence >= 0.7:
            certainty = "khá chắc chắn"
        elif confidence >= 0.5:
            certainty = "có khả năng"
        else:
            certainty = "không chắc chắn"
        
        interpretation = f"Model {certainty} rằng đây là: {class_name} (độ tin cậy: {confidence:.1%})"
        
        if not results['is_confident']:
            interpretation += "\n⚠ Cảnh báo: Độ tin cậy thấp. Nên kiểm tra lại hoặc tham khảo chuyên gia."
        
        return interpretation
    
    def batch_predict(self, preprocessed_images):
        """
        Make predictions on multiple images
        
        Args:
            preprocessed_images: Batch of preprocessed images
            
        Returns:
            list: List of prediction results
        """
        # Convert to tensor
        if isinstance(preprocessed_images, np.ndarray):
            images_tensor = torch.from_numpy(preprocessed_images).float()
            if images_tensor.dim() == 4 and images_tensor.shape[-1] == 3:
                images_tensor = images_tensor.permute(0, 3, 1, 2)
        else:
            images_tensor = preprocessed_images
        
        images_tensor = images_tensor.to(self.device)
        
        # Make predictions
        with torch.no_grad():
            outputs = self.model(images_tensor)
            probabilities = F.softmax(outputs, dim=1)
            probabilities = probabilities.cpu().numpy()
        
        results = []
        for i, probs in enumerate(probabilities):
            result = {
                'predicted_class_idx': int(np.argmax(probs)),
                'predicted_class_name': self.class_names[np.argmax(probs)],
                'confidence': float(np.max(probs))
            }
            results.append(result)
        
        return results