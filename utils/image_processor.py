"""
Image processing utilities
"""
import cv2
import numpy as np
from PIL import Image
import os
import sys
from werkzeug.datastructures import FileStorage
import io
import random
# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class ImageProcessor:
    def __init__(self, img_size=config.IMG_SIZE, normalize=config.NORMALIZE):
        self.img_size = img_size
        self.normalize = normalize
        self.mean = np.array(config.MEAN)
        self.std = np.array(config.STD)
    
    def load_image(self, image_source):
        """
        Load image from file path, PIL Image, or Streamlit uploaded file

        Args:
            image_source: File path (str), PIL Image, or Streamlit UploadedFile

        Returns:
            numpy.ndarray: Processed image
        """
        if isinstance(image_source, str):
            img = Image.open(image_source)
        elif isinstance(image_source, Image.Image):
            img = image_source
        # Case 3: FileStorage (uploaded file in Flask)
        elif isinstance(image_source, FileStorage):
            img = Image.open(image_source.stream)
        elif isinstance(image_source, (bytes, bytearray)):
            img = Image.open(io.BytesIO(image_source))
        # Case 5: Streamlit UploadedFile
        elif hasattr(image_source, 'read'):
            img = Image.open(image_source)
        else:
            raise ValueError("Image source must be file path, PIL Image, or uploaded file")
        
        # Convert to RGB if needed
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        return np.array(img)
    
    def preprocess_for_model(self, image, apply_augmentation=False):
        """
        Preprocess image for model prediction
        Includes all transformations used during training
        
        Args:
            image: numpy array of image (H, W, C) in RGB
            apply_augmentation: Whether to apply data augmentation (set to False for inference)
            
        Returns:
            numpy.ndarray: Preprocessed image ready for model (1, H, W, C)
        """
        # 1. Resize to 224x224
        img_resized = cv2.resize(image, self.img_size, interpolation=cv2.INTER_LINEAR)
        
        # 2. Apply data augmentation (only during training, not for inference)
        if apply_augmentation:
            img_resized = self._apply_augmentation(img_resized)
        
        # 3. Convert to float32
        img_float = img_resized.astype(np.float32)
        
        # 4. Normalize to [0, 1]
        img_float = img_float / 255.0
        
        # 5. Normalize with ImageNet mean and std
        if self.normalize:
            img_float = (img_float - self.mean) / self.std
        
        # Note: DO NOT normalize to [-1, 1] here because we're using ImageNet normalization
        # The ImageNet normalization already handles the scaling appropriately
        
        # 6. Add batch dimension
        img_batch = np.expand_dims(img_float, axis=0)
        
        return img_batch
    
    def _apply_augmentation(self, image):
        """
        Apply data augmentation techniques
        (Used during training, not during inference)
        
        Augmentations include:
        - Horizontal flip
        - Random rotation (90 degrees)
        - Random shift, zoom
        - Brightness and contrast adjustment
        
        Args:
            image: numpy array of image (H, W, C)
            
        Returns:
            numpy.ndarray: Augmented image
        """
        img = image.copy()
        
        # 1. Random horizontal flip (50% probability)
        if random.random() > 0.5:
            img = cv2.flip(img, 1)
        
        # 2. Random rotation by 90 degrees (25% probability for each direction)
        rotation_choice = random.random()
        if rotation_choice < 0.25:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        elif rotation_choice < 0.5:
            img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif rotation_choice < 0.75:
            img = cv2.rotate(img, cv2.ROTATE_180)
        
        # 3. Random shift and zoom (affine transformation)
        if random.random() > 0.5:
            img = self._random_shift_zoom(img)
        
        # 4. Random brightness and contrast adjustment
        if random.random() > 0.5:
            img = self._adjust_brightness_contrast(img)
        
        return img
    
    def _random_shift_zoom(self, image, shift_range=0.1, zoom_range=0.1):
        """
        Apply random shift and zoom
        
        Args:
            image: numpy array of image
            shift_range: Maximum shift as fraction of image size
            zoom_range: Maximum zoom as fraction (0.1 = ±10%)
            
        Returns:
            numpy.ndarray: Transformed image
        """
        h, w = image.shape[:2]
        
        # Random shift
        shift_x = int(w * shift_range * (random.random() * 2 - 1))
        shift_y = int(h * shift_range * (random.random() * 2 - 1))
        
        # Random zoom
        zoom = 1.0 + zoom_range * (random.random() * 2 - 1)
        
        # Create transformation matrix
        M = np.float32([
            [zoom, 0, shift_x],
            [0, zoom, shift_y]
        ])
        
        # Apply affine transformation
        img_transformed = cv2.warpAffine(
            image, 
            M, 
            (w, h), 
            borderMode=cv2.BORDER_REFLECT
        )
        
        return img_transformed
    
    def _adjust_brightness_contrast(self, image, brightness_range=0.2, contrast_range=0.2):
        """
        Randomly adjust brightness and contrast
        
        Args:
            image: numpy array of image (uint8 or float)
            brightness_range: Maximum brightness adjustment (±20%)
            contrast_range: Maximum contrast adjustment (±20%)
            
        Returns:
            numpy.ndarray: Adjusted image
        """
        # Ensure image is in uint8 format
        if image.dtype != np.uint8:
            img = (image * 255).astype(np.uint8)
        else:
            img = image.copy()
        
        # Random brightness adjustment
        brightness_delta = int(255 * brightness_range * (random.random() * 2 - 1))
        
        # Random contrast adjustment
        contrast_factor = 1.0 + contrast_range * (random.random() * 2 - 1)
        
        # Apply adjustments
        img = cv2.convertScaleAbs(img, alpha=contrast_factor, beta=brightness_delta)
        
        return img
    
    def normalize_to_minus_one_one(self, image):
        """
        Normalize image to [-1, 1] range
        (Alternative normalization method)
        
        Args:
            image: numpy array of image in [0, 255] or [0, 1]
            
        Returns:
            numpy.ndarray: Image normalized to [-1, 1]
        """
        if image.max() > 1.0:
            # Image is in [0, 255]
            img_normalized = (image / 127.5) - 1.0
        else:
            # Image is in [0, 1]
            img_normalized = (image * 2.0) - 1.0
        
        return img_normalized.astype(np.float32)
    
    def enhance_image(self, image):
        """
        Enhance image quality for better visualization
        
        Args:
            image: numpy array of image
            
        Returns:
            numpy.ndarray: Enhanced image
        """
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        # Merge channels
        enhanced_lab = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)
        
        return enhanced
    
    def detect_leaf_region(self, image):
        """
        Detect leaf region using color segmentation
        
        Args:
            image: numpy array of image (RGB)
            
        Returns:
            numpy.ndarray: Binary mask of leaf region
        """
        # Convert to HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        
        # Define range for green color (leaves)
        lower_green = np.array([25, 40, 40])
        upper_green = np.array([90, 255, 255])
        
        # Create mask
        mask = cv2.inRange(hsv, lower_green, upper_green)
        
        # Morphological operations to clean up mask
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        return mask
    
    def extract_features(self, image):
        """
        Extract basic features from image
        
        Args:
            image: numpy array of image
            
        Returns:
            dict: Dictionary of features
        """
        features = {}
        
        # Color features
        features['mean_rgb'] = np.mean(image, axis=(0, 1))
        features['std_rgb'] = np.std(image, axis=(0, 1))
        
        # Convert to HSV for color analysis
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        features['mean_hsv'] = np.mean(hsv, axis=(0, 1))
        
        # Texture features using gray image
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        features['contrast'] = np.std(gray)
        features['brightness'] = np.mean(gray)
        
        return features
    
    def apply_filters(self, image, filter_type='none'):
        """
        Apply various filters to image
        
        Args:
            image: numpy array of image
            filter_type: Type of filter ('none', 'blur', 'sharpen', 'edge')
            
        Returns:
            numpy.ndarray: Filtered image
        """
        if filter_type == 'blur':
            return cv2.GaussianBlur(image, (5, 5), 0)
        elif filter_type == 'sharpen':
            kernel = np.array([[-1,-1,-1],
                              [-1, 9,-1],
                              [-1,-1,-1]])
            return cv2.filter2D(image, -1, kernel)
        elif filter_type == 'edge':
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray, 100, 200)
            return cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
        else:
            return image
    
    def resize_maintain_aspect_ratio(self, image, target_size):
        """
        Resize image while maintaining aspect ratio
        
        Args:
            image: numpy array of image
            target_size: tuple (width, height)
            
        Returns:
            numpy.ndarray: Resized image
        """
        h, w = image.shape[:2]
        target_w, target_h = target_size
        
        # Calculate scaling factor
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # Resize
        resized = cv2.resize(image, (new_w, new_h))
        
        # Create canvas and center image
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        y_offset = (target_h - new_h) // 2
        x_offset = (target_w - new_w) // 2
        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
        
        return canvas
    
    def get_augmentation_preview(self, image, num_samples=6):
        """
        Generate preview of augmented images
        
        Args:
            image: numpy array of image
            num_samples: Number of augmented samples to generate
            
        Returns:
            list: List of augmented images
        """
        augmented_images = []
        
        # Resize first
        img_resized = cv2.resize(image, self.img_size, interpolation=cv2.INTER_LINEAR)
        
        for _ in range(num_samples):
            img_aug = self._apply_augmentation(img_resized)
            augmented_images.append(img_aug)
        
        return augmented_images