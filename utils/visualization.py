"""
Visualization utilities including Grad-CAM heatmaps for PyTorch
"""
import cv2
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib import cm
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config

class Visualizer:
    def __init__(self, model):
        self.model = model
        self.colormap = config.HEATMAP_COLORMAP
        self.alpha = config.HEATMAP_ALPHA
        self.device = torch.device(config.DEVICE)
        self.gradients = None
        self.activations = None
    
    def _register_hooks(self, target_layer):
        """Register forward and backward hooks"""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        forward_handle = target_layer.register_forward_hook(forward_hook)
        backward_handle = target_layer.register_full_backward_hook(backward_hook)
        
        return forward_handle, backward_handle
    
    def generate_gradcam(self, image, preprocessed_image, predicted_class_idx, layer_name=None):
        """
        Generate Grad-CAM heatmap for PyTorch model
        
        Args:
            image: Original image (numpy array)
            preprocessed_image: Preprocessed image  (numpy array)
            predicted_class_idx: Index of predicted class
            layer_name: Name of layer to visualize (None for auto-detect)
            
        Returns:
            numpy.ndarray: Heatmap overlay on original image
        """
        # Find target layer
        target_layer = self._find_target_layer(layer_name)
        
        if target_layer is None:
            print("⚠ No suitable layer found. Using basic attention map.")
            return self._generate_basic_attention(image, preprocessed_image)
        
        try:
            # Register hooks
            forward_handle, backward_handle = self._register_hooks(target_layer)
            
            # Convert to tensor
            if isinstance(preprocessed_image, np.ndarray):
                image_tensor = torch.from_numpy(preprocessed_image).float()
                if image_tensor.dim() == 4 and image_tensor.shape[-1] == 3:
                    image_tensor = image_tensor.permute(0, 3, 1, 2)
            else:
                image_tensor = preprocessed_image
            
            image_tensor = image_tensor.to(self.device)
            image_tensor.requires_grad = True
            
            # Forward pass
            self.model.zero_grad()
            output = self.model(image_tensor)
            
            # Backward pass
            class_loss = output[0, predicted_class_idx]
            class_loss.backward()
            
            # Calculate Grad-CAM
            gradients = self.gradients.cpu().numpy()[0]
            activations = self.activations.cpu().numpy()[0]
            
            # Global average pooling of gradients
            weights = np.mean(gradients, axis=(1, 2))
            
            # Weighted combination of activation maps
            cam = np.zeros(activations.shape[1:], dtype=np.float32)
            for i, w in enumerate(weights):
                cam += w * activations[i]
            
            # ReLU
            cam = np.maximum(cam, 0)
            
            # Normalize
            if cam.max() != 0:
                cam = cam / cam.max()
            
            # Resize to original image size
            cam_resized = cv2.resize(cam, (image.shape[1], image.shape[0]))
            
            # Create overlay
            overlay = self._create_heatmap_overlay(image, cam_resized)
            
            # Remove hooks
            forward_handle.remove()
            backward_handle.remove()
            
            return overlay
            
        except Exception as e:
            print(f"⚠ Error generating Grad-CAM: {str(e)}")
            return self._generate_basic_attention(image, preprocessed_image)
    
    def _find_target_layer(self, layer_name=None):
        """Find suitable layer for Grad-CAM"""
        if layer_name:
            for name, module in self.model.named_modules():
                if name == layer_name:
                    return module
        
        # Auto-detect: find last convolutional layer
        target_layer = None
        for name, module in self.model.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                target_layer = module
        
        return target_layer
    
    def _generate_basic_attention(self, image, preprocessed_image):
        """Generate basic attention map as fallback"""
        try:
            # Convert to tensor
            if isinstance(preprocessed_image, np.ndarray):
                image_tensor = torch.from_numpy(preprocessed_image).float()
                if image_tensor.dim() == 4 and image_tensor.shape[-1] == 3:
                    image_tensor = image_tensor.permute(0, 3, 1, 2)
            else:
                image_tensor = preprocessed_image
            
            image_tensor = image_tensor.to(self.device)
            image_tensor.requires_grad = True
            
            # Forward pass
            output = self.model(image_tensor)
            top_class = output.argmax(dim=1)
            
            # Backward pass
            self.model.zero_grad()
            output[0, top_class].backward()
            
            # Get gradients
            gradients = image_tensor.grad.cpu().numpy()[0]
            
            # Create attention map
            attention = np.abs(gradients).mean(axis=0)
            attention = (attention - attention.min()) / (attention.max() - attention.min() + 1e-8)
            
            # Resize
            attention_resized = cv2.resize(attention, (image.shape[1], image.shape[0]))
            
            # Create overlay
            overlay = self._create_heatmap_overlay(image, attention_resized)
            
            return overlay
            
        except Exception as e:
            print(f"⚠ Error generating basic attention: {str(e)}")
            return image
    
    def _create_heatmap_overlay(self, image, heatmap):
        """Create heatmap overlay on image"""
        # Convert heatmap to RGB
        heatmap_colored = cm.get_cmap(self.colormap)(heatmap)[:, :, :3]
        heatmap_colored = (heatmap_colored * 255).astype(np.uint8)
        
        # Ensure image is uint8
        if image.dtype != np.uint8:
            image_uint8 = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
        else:
            image_uint8 = image
        
        # Create overlay
        overlay = cv2.addWeighted(image_uint8, 1 - self.alpha, heatmap_colored, self.alpha, 0)
        
        return overlay
    
    def create_comparison_plot(self, original, overlay, prediction_results):
        """Create side-by-side comparison plot"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Original image
        axes[0].imshow(original)
        axes[0].set_title('Ảnh gốc', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        # Heatmap overlay
        axes[1].imshow(overlay)
        title = f"Vùng bệnh - {prediction_results['predicted_class_name']}\n"
        title += f"Độ tin cậy: {prediction_results['confidence']:.1%}"
        axes[1].set_title(title, fontsize=14, fontweight='bold')
        axes[1].axis('off')
        
        plt.tight_layout()
        return fig
    
    def plot_top_predictions(self, prediction_results):
        """Plot bar chart of top predictions"""
        top_preds = prediction_results['top_predictions']
        
        classes = [p['class_name'] for p in top_preds]
        probs = [p['probability'] for p in top_preds]
        
        colors = [config.COLORS['diseased'] if i == 0 else config.COLORS['info'] 
                  for i in range(len(classes))]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(classes, probs, color=colors)
        
        for i, (bar, prob) in enumerate(zip(bars, probs)):
            width = bar.get_width()
            ax.text(width + 0.01, bar.get_y() + bar.get_height()/2,
                   f'{prob:.1%}', ha='left', va='center', fontweight='bold')
        
        ax.set_xlabel('Xác suất', fontsize=12, fontweight='bold')
        ax.set_title('Top dự đoán', fontsize=14, fontweight='bold')
        ax.set_xlim(0, 1)
        ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def highlight_diseased_regions(self, image, heatmap, threshold=0.6):
        """Highlight diseased regions using contours"""
        # Threshold heatmap
        _, binary = cv2.threshold((heatmap * 255).astype(np.uint8), 
                                  int(threshold * 255), 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Draw contours on image
        result = image.copy()
        cv2.drawContours(result, contours, -1, (255, 0, 0), 2)
        
        # Add bounding boxes
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Add area text
            area = cv2.contourArea(contour)
            cv2.putText(result, f"{area:.0f}px", (x, y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return result