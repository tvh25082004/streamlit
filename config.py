import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
ASSETS_DIR = os.path.join(BASE_DIR, 'assets')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
PREDICTIONS_DIR = os.path.join(OUTPUT_DIR, 'predictions')
HEATMAPS_DIR = os.path.join(OUTPUT_DIR, 'heatmaps')

# Create directories if they don't exist
for directory in [OUTPUT_DIR, PREDICTIONS_DIR, HEATMAPS_DIR]:
    os.makedirs(directory, exist_ok=True)

# Model configuration
MODEL_PATH = os.path.join(MODEL_DIR, 'last_checkpoint.pth')
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, 'class_names.json')
# Model framework

MODEL_FRAMEWORK = 'pytorch'  # 'pytorch' or 'tensorflow'
# Device configuration
DEVICE = 'cpu'  # 'cuda' or 'cpu'

# Image processing parameters
IMG_SIZE = (224, 224)  # Kích thước ảnh đầu vào cho model
IMG_CHANNELS = 3
NORMALIZE = True
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Data augmentation parameters (for reference/documentation)
AUGMENTATION_CONFIG = {
    'horizontal_flip': True,
    'rotation_90': True,
    'shift_range': 0.1,      # 10% shift
    'zoom_range': 0.1,       # ±10% zoom
    'brightness_range': 0.2, # ±20% brightness
    'contrast_range': 0.2,   # ±20% contrast
}

# Prediction parameters
CONFIDENCE_THRESHOLD = 0.5
TOP_K_PREDICTIONS = 3

# Visualization parameters
HEATMAP_COLORMAP = 'jet'  # 'jet', 'viridis', 'hot', 'cool'
HEATMAP_ALPHA = 0.4
OVERLAY_INTENSITY = 0.6

# App configuration
APP_TITLE = "🌿 Plant Disease Detection System"
APP_ICON = "🌱"
PAGE_CONFIG = {
    "page_title": "Plant Disease Detection",
    "page_icon": "🌿",
    "layout": "wide",
    "initial_sidebar_state": "expanded"
}

# Supported image formats
SUPPORTED_FORMATS = ['jpg', 'jpeg', 'png', 'bmp']

# Color scheme
COLORS = {
    'healthy': '#28a745',
    'diseased': '#dc3545',
    'warning': '#ffc107',
    'info': '#17a2b8'
}

# Disease information (có thể mở rộng)
DISEASE_INFO = {
    'healthy': {
        'description': 'Lá cây khỏe mạnh, không có dấu hiệu bệnh.',
        'recommendations': [
            'Duy trì chế độ tưới nước đều đặn',
            'Bón phân định kỳ theo khuyến cáo',
            'Kiểm tra định kỳ để phát hiện sớm bệnh'
        ]
    },
    'default': {
        'description': 'Đã phát hiện bệnh trên lá cây.',
        'recommendations': [
            'Cách ly cây bị bệnh khỏi cây khỏe',
            'Loại bỏ lá bị bệnh nặng',
            'Sử dụng thuốc trị bệnh phù hợp',
            'Cải thiện điều kiện thông gió',
            'Tham khảo chuyên gia nông nghiệp'
        ]
    }
}