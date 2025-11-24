"""
Plant Disease Detection - Main Streamlit Application
"""
import streamlit as st
import os
import sys
from datetime import datetime
import json
from PIL import Image
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# Add utils to path
sys.path.append(os.path.dirname(__file__))

# Import custom modules
import config
from utils.image_processor import ImageProcessor
from utils.model_loader_pytorch import ModelLoader
from utils.predictor import DiseasePredictor
from utils.visualization import Visualizer
# Page configuration
st.set_page_config(**config.PAGE_CONFIG)

# Custom CSS
def load_custom_css():
    """Load custom CSS styling"""
    st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #2E7D32;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(135deg, #E8F5E9 0%, #C8E6C9 100%);
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #1B5E20;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
        padding-left: 10px;
        border-left: 4px solid #4CAF50;
    }
    
    .info-box {
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
        border-left: 4px solid;
    }
    
    .info-box.success {
        background-color: #E8F5E9;
        border-color: #4CAF50;
    }
    
    .info-box.warning {
        background-color: #FFF3E0;
        border-color: #FF9800;
    }
    
    .info-box.error {
        background-color: #FFEBEE;
        border-color: #F44336;
    }
    
    .info-box.info {
        background-color: #E3F2FD;
        border-color: #2196F3;
    }
    
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        text-align: center;
        margin: 0.5rem 0;
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1976D2;
    }
    
    .metric-label {
        font-size: 1rem;
        color: #666;
        margin-top: 0.5rem;
    }
    
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    
    .prediction-title {
        font-size: 1.8rem;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    
    .prediction-value {
        font-size: 3rem;
        font-weight: bold;
        margin: 1rem 0;
    }
    
    .confidence-bar {
        background: rgba(255,255,255,0.3);
        height: 30px;
        border-radius: 15px;
        overflow: hidden;
        margin-top: 1rem;
    }
    
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: bold;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 8px;
        font-size: 1.1rem;
        transition: all 0.3s;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.3);
    }
    
    .upload-section {
        background: #F5F5F5;
        padding: 2rem;
        border-radius: 10px;
        border: 2px dashed #BDBDBD;
        text-align: center;
        margin: 1rem 0;
    }
    
    .footer {
        text-align: center;
        padding: 2rem;
        color: #666;
        margin-top: 3rem;
        border-top: 1px solid #E0E0E0;
    }
    </style>
    """, unsafe_allow_html=True)

# Initialize session state
def init_session_state():
    """Initialize session state variables"""
    if 'model_loaded' not in st.session_state:
        st.session_state.model_loaded = False
    if 'model' not in st.session_state:
        st.session_state.model = None
    if 'class_names' not in st.session_state:
        st.session_state.class_names = None
    if 'processor' not in st.session_state:
        st.session_state.processor = None
    if 'predictor' not in st.session_state:
        st.session_state.predictor = None
    if 'visualizer' not in st.session_state:
        st.session_state.visualizer = None
    if 'history' not in st.session_state:
        st.session_state.history = []

@st.cache_resource
def load_model_cached():
    """Load model with caching"""
    try:
        loader = ModelLoader()
        model, class_names = loader.initialize()
        return model, class_names, loader.get_model_info()
    except Exception as e:
        st.error(f"❌ Lỗi khi load model: {str(e)}")
        return None, None, None

def initialize_components():
    """Initialize all components"""
    if not st.session_state.model_loaded:
        with st.spinner("🔄 Đang tải mô hình..."):
            model, class_names, model_info = load_model_cached()
            
            if model is not None:
                st.session_state.model = model
                st.session_state.class_names = class_names
                st.session_state.processor = ImageProcessor()
                st.session_state.predictor = DiseasePredictor(model, class_names)
                st.session_state.visualizer = Visualizer(model)
                st.session_state.model_loaded = True
                st.session_state.model_info = model_info
                st.success("✅ Mô hình đã được tải thành công!")
            else:
                st.error("❌ Không thể tải mô hình. Vui lòng kiểm tra lại.")
                st.stop()

def display_header():
    """Display application header"""
    st.markdown('<div class="main-header">🌿 Hệ Thống Phát Hiện Bệnh Cây Trồng</div>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box info">
    <b>Chức năng chính:</b>
    <ul>
        <li>✨ Nhận dạng bệnh trên lá cây từ ảnh</li>
        <li>🔍 Phân tích và đánh dấu vùng bị bệnh</li>
        <li>📊 Hiển thị độ tin cậy và thống kê chi tiết</li>
        <li>💡 Đưa ra khuyến nghị xử lý</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

def display_sidebar():
    """Display sidebar with settings and info"""
    st.sidebar.title("⚙️ Cài đặt")
    
    # Model information
    if st.session_state.model_loaded:
        st.sidebar.success("✅ Model đã sẵn sàng")
        
        with st.sidebar.expander("📊 Thông tin Model"):
            info = st.session_state.model_info
            st.write(f"**Số lớp:** {info['num_classes']}")
            st.write(f"**Số tham số:** {info['num_parameters']:,}")
            st.write(f"**Số layers:** {info['num_layers']}")
            st.write(f"**Input shape:** {info['input_shape']}")
    
    # Settings
    st.sidebar.markdown("### 🎨 Tùy chỉnh hiển thị")
    
    show_original = st.sidebar.checkbox("Hiển thị ảnh gốc", value=True)
    show_heatmap = st.sidebar.checkbox("Hiển thị Grad-CAM", value=True)
    show_highlighted = st.sidebar.checkbox("Đánh dấu vùng bệnh", value=True)
    show_probability = st.sidebar.checkbox("Biểu đồ xác suất", value=True)
    
    st.sidebar.markdown("### 🔧 Tham số")
    
    confidence_threshold = st.sidebar.slider(
        "Ngưỡng tin cậy tối thiểu",
        min_value=0.0,
        max_value=1.0,
        value=config.CONFIDENCE_THRESHOLD,
        step=0.05
    )
    
    heatmap_intensity = st.sidebar.slider(
        "Độ đậm của heatmap",
        min_value=0.0,
        max_value=1.0,
        value=config.HEATMAP_ALPHA,
        step=0.05
    )
    
    disease_threshold = st.sidebar.slider(
        "Ngưỡng phát hiện vùng bệnh",
        min_value=0.0,
        max_value=1.0,
        value=0.6,
        step=0.05
    )
    
    # About section
    st.sidebar.markdown("---")
    st.sidebar.markdown("### ℹ️ Thông tin")
    st.sidebar.info("""
    **Phiên bản:** 1.0.0  
    **Model:** Mobile-ViT  
    **Framework:** Pytorch
    **Ngày cập nhật:** 2025-01-30
    """)
    
    # Export history
    if st.sidebar.button("📥 Xuất lịch sử dự đoán"):
        if len(st.session_state.history) > 0:
            export_history()
        else:
            st.sidebar.warning("Chưa có dữ liệu để xuất")
    
    return {
        'show_original': show_original,
        'show_heatmap': show_heatmap,
        'show_highlighted': show_highlighted,
        'show_probability': show_probability,
        'confidence_threshold': confidence_threshold,
        'heatmap_intensity': heatmap_intensity,
        'disease_threshold': disease_threshold
    }

def upload_image_section():
    """Image upload section"""
    st.markdown('<div class="sub-header">📤 Tải ảnh lên</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Chọn ảnh lá cây cần phân tích",
            type=config.SUPPORTED_FORMATS,
            help="Hỗ trợ các định dạng: " + ", ".join(config.SUPPORTED_FORMATS)
        )
    
    with col2:
        use_sample = st.checkbox("Sử dụng ảnh mẫu")
        if use_sample:
            sample_images = get_sample_images()
            if sample_images:
                selected_sample = st.selectbox("Chọn ảnh mẫu", sample_images)
                if selected_sample:
                    uploaded_file = selected_sample
    
    return uploaded_file

def get_sample_images():
    """Get list of sample images"""
    sample_dir = os.path.join(config.ASSETS_DIR, 'sample_images')
    if os.path.exists(sample_dir):
        samples = [os.path.join(sample_dir, f) for f in os.listdir(sample_dir) 
                   if f.lower().endswith(tuple(config.SUPPORTED_FORMATS))]
        return samples if samples else None
    return None

def process_and_predict(image_source, settings):
    """Process image and make prediction"""
    try:
        # Load and process image
        processor = st.session_state.processor
        predictor = st.session_state.predictor
        visualizer = st.session_state.visualizer
        
        # Update settings
        visualizer.alpha = settings['heatmap_intensity']
        predictor.confidence_threshold = settings['confidence_threshold']
        
        # Load image
        original_image = processor.load_image(image_source)
        
        # Display original image
        if settings['show_original']:
            st.markdown('<div class="sub-header">🖼️ Ảnh gốc</div>', unsafe_allow_html=True)
            st.image(original_image, caption="Ảnh đầu vào", use_container_width=True)
        
        # Display augmentation preview (optional)
        with st.expander("🎨 Xem Data Augmentation Preview"):
            display_augmentation_preview(original_image)

        # Preprocess for model
        with st.spinner("⚙️ Đang xử lý ảnh..."):
            preprocessed = processor.preprocess_for_model(original_image)
        
        # Make prediction
        with st.spinner("🤖 Đang phân tích..."):
            results = predictor.predict(preprocessed)
        
        # Display prediction results
        display_prediction_results(results, original_image, preprocessed, settings)
        
        # Add to history
        add_to_history(results, original_image)
        
        return results
        
    except Exception as e:
        st.error(f"❌ Lỗi khi xử lý: {str(e)}")
        st.exception(e)
        return None

def display_prediction_results(results, original_image, preprocessed, settings):
    """Display comprehensive prediction results"""
    
    # Main prediction card
    st.markdown('<div class="sub-header">🎯 Kết quả dự đoán</div>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Bệnh phát hiện</div>
            <div class="metric-value" style="color: {'#4CAF50' if 'healthy' in results['predicted_class_name'].lower() else '#F44336'}; font-size: 1.5rem;">
                {results['predicted_class_name']}
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        confidence_color = "#4CAF50" if results['confidence'] >= 0.8 else "#FF9800" if results['confidence'] >= 0.5 else "#F44336"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Độ tin cậy</div>
            <div class="metric-value" style="color: {confidence_color};">
                {results['confidence']:.1%}
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        status = "✅ Tin cậy" if results['is_confident'] else "⚠️ Cần xác nhận"
        status_color = "#4CAF50" if results['is_confident'] else "#FF9800"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Trạng thái</div>
            <div style="color: {status_color}; font-size: 1.5rem; font-weight: bold; margin-top: 1rem;">
                {status}
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # Interpretation
    st.info(f"💡 {results['interpretation']}")
    
    # Grad-CAM heatmap
    if settings['show_heatmap']:
        st.markdown('<div class="sub-header">🔥 Phân tích vùng bệnh (Grad-CAM)</div>', 
                    unsafe_allow_html=True)
        
        with st.spinner("Đang tạo heatmap..."):
            try:
                heatmap_overlay = st.session_state.visualizer.generate_gradcam(
                    original_image, 
                    preprocessed, 
                    results['predicted_class_idx']
                )
                
                col1, col2 = st.columns(2)
                with col1:
                    st.image(original_image, caption="Ảnh gốc", use_container_width=True)
                with col2:
                    st.image(heatmap_overlay, caption="Grad-CAM Heatmap (Vùng màu đỏ = Vùng bệnh)", 
                            use_container_width=True)
                
                st.info("ℹ️ **Giải thích:** Vùng màu đỏ/vàng thể hiện những khu vực mà model chú ý nhiều nhất khi đưa ra dự đoán. Đây thường là vùng có dấu hiệu bệnh.")
                
            except Exception as e:
                st.warning(f"⚠️ Không thể tạo Grad-CAM: {str(e)}")
    
    # Highlighted diseased regions
    if settings['show_highlighted']:
        st.markdown('<div class="sub-header">🎨 Đánh dấu vùng bệnh</div>', 
                    unsafe_allow_html=True)
        
        try:
            # Generate heatmap first
            heatmap_overlay = st.session_state.visualizer.generate_gradcam(
                original_image, 
                preprocessed, 
                results['predicted_class_idx']
            )
            
            # Extract just the heatmap values
            # This is a simplified version - you may need to adjust based on your heatmap generation
            with st.spinner("Đang phát hiện vùng bệnh..."):
                # Create a simple heatmap from the overlay
                gray_heatmap = cv2.cvtColor(heatmap_overlay, cv2.COLOR_RGB2GRAY)
                normalized_heatmap = gray_heatmap / 255.0
                
                highlighted = st.session_state.visualizer.highlight_diseased_regions(
                    original_image, 
                    normalized_heatmap,
                    threshold=settings['disease_threshold']
                )
                
                st.image(highlighted, caption="Vùng bệnh được đánh dấu (hộp màu xanh)", 
                        use_container_width=True)
                
                st.info("ℹ️ **Giải thích:** Các hộp màu xanh lá đánh dấu vùng được model xác định là có khả năng bị bệnh cao.")
                
        except Exception as e:
            st.warning(f"⚠️ Không thể đánh dấu vùng bệnh: {str(e)}")
    
    # Top predictions probability chart
    if settings['show_probability']:
        st.markdown('<div class="sub-header">📊 Phân bố xác suất các bệnh</div>', 
                    unsafe_allow_html=True)
        
        display_probability_chart(results)
    
    # Disease information and recommendations
    display_disease_info(results)

def display_probability_chart(results):
    """Display probability chart using Plotly"""
    top_preds = results['top_predictions']
    
    # Create dataframe
    df = pd.DataFrame({
        'Loại bệnh': [p['class_name'] for p in top_preds],
        'Xác suất': [p['probability'] for p in top_preds]
    })
    
    # Create horizontal bar chart
    fig = go.Figure(data=[
        go.Bar(
            y=df['Loại bệnh'],
            x=df['Xác suất'],
            orientation='h',
            marker=dict(
                color=df['Xác suất'],
                colorscale='RdYlGn',
                showscale=False
            ),
            text=[f"{p:.1%}" for p in df['Xác suất']],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title="Top dự đoán",
        xaxis_title="Xác suất",
        yaxis_title="",
        height=300,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Detailed table
    with st.expander("📋 Xem chi tiết tất cả các lớp"):
        all_probs = results['all_probabilities']
        class_names = st.session_state.class_names

        # Ensure arrays have the same length to avoid ValueError
        min_len = min(len(class_names), len(all_probs))
        if len(class_names) != len(all_probs):
            st.warning(f"⚠️ Số lượng lớp không khớp: {len(class_names)} lớp vs {len(all_probs)} xác suất. Sử dụng {min_len} lớp đầu tiên.")
            class_names = class_names[:min_len]
            all_probs = all_probs[:min_len]

        df_all = pd.DataFrame({
            'Loại bệnh': class_names,
            'Xác suất (%)': [f"{p*100:.2f}" for p in all_probs],
            'Xác suất': all_probs
        })
        df_all = df_all.sort_values('Xác suất', ascending=False).reset_index(drop=True)
        df_all.index = df_all.index + 1
        
        st.dataframe(df_all[['Loại bệnh', 'Xác suất (%)']], use_container_width=True)

def display_disease_info(results):
    """Display disease information and recommendations"""
    st.markdown('<div class="sub-header">💊 Thông tin và Khuyến nghị</div>', 
                unsafe_allow_html=True)
    
    disease_name = results['predicted_class_name']
    
    # Get disease info from config
    if disease_name.lower() == 'healthy':
        info = config.DISEASE_INFO.get('healthy', config.DISEASE_INFO['default'])
        info_type = "success"
    else:
        info = config.DISEASE_INFO.get(disease_name.lower(), config.DISEASE_INFO['default'])
        info_type = "warning"
    
    # Display description
    st.markdown(f"""
    <div class="info-box {info_type}">
    <b>📝 Mô tả:</b><br>
    {info['description']}
    </div>
    """, unsafe_allow_html=True)
    
    # Display recommendations
    st.markdown("**🔧 Khuyến nghị xử lý:**")
    for i, rec in enumerate(info['recommendations'], 1):
        st.markdown(f"{i}. {rec}")
    
    # Warning if low confidence
    if not results['is_confident']:
        st.warning("""
        ⚠️ **Cảnh báo:** Độ tin cậy của dự đoán thấp. Đề xuất:
        - Chụp lại ảnh với ánh sáng tốt hơn
        - Đảm bảo lá cây nằm trong khung hình rõ ràng
        - Tham khảo ý kiến chuyên gia nông nghiệp
        """)

import cv2

def add_to_history(results, image):
    """Add prediction to history"""
    history_entry = {
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'disease': results['predicted_class_name'],
        'confidence': results['confidence'],
        'image': image
    }
    st.session_state.history.append(history_entry)
    
    # Keep only last 10 entries
    if len(st.session_state.history) > 10:
        st.session_state.history.pop(0)

def display_history():
    """Display prediction history"""
    if len(st.session_state.history) == 0:
        st.info("📭 Chưa có lịch sử dự đoán")
        return
    
    st.markdown('<div class="sub-header">📜 Lịch sử dự đoán</div>', unsafe_allow_html=True)
    
    # Create dataframe
    df_history = pd.DataFrame([
        {
            'Thời gian': entry['timestamp'],
            'Bệnh': entry['disease'],
            'Độ tin cậy': f"{entry['confidence']:.1%}"
        }
        for entry in reversed(st.session_state.history)
    ])
    
    st.dataframe(df_history, use_container_width=True)
    
    # Statistics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Tổng số dự đoán", len(st.session_state.history))
    
    with col2:
        avg_conf = np.mean([e['confidence'] for e in st.session_state.history])
        st.metric("Độ tin cậy TB", f"{avg_conf:.1%}")
    
    with col3:
        disease_counts = {}
        for entry in st.session_state.history:
            disease = entry['disease']
            disease_counts[disease] = disease_counts.get(disease, 0) + 1
        most_common = max(disease_counts, key=disease_counts.get)
        st.metric("Bệnh phổ biến nhất", most_common)

def export_history():
    """Export history to JSON"""
    if len(st.session_state.history) == 0:
        return
    
    # Prepare data (exclude images)
    export_data = [
        {
            'timestamp': entry['timestamp'],
            'disease': entry['disease'],
            'confidence': float(entry['confidence'])
        }
        for entry in st.session_state.history
    ]
    
    # Save to file
    filename = f"prediction_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    filepath = os.path.join(config.OUTPUT_DIR, filename)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(export_data, f, ensure_ascii=False, indent=2)
    
    st.sidebar.success(f"✅ Đã xuất: {filename}")
    
    # Provide download button
    with open(filepath, 'r', encoding='utf-8') as f:
        st.sidebar.download_button(
            label="⬇️ Tải xuống",
            data=f.read(),
            file_name=filename,
            mime='application/json'
        )

def display_footer():
    """Display footer"""
    st.markdown("---")
    st.markdown("""
    <div class="footer">
    <p><b>🌿 Plant Disease Detection System</b></p>
    <p>Developed with ❤️ using Streamlit & TensorFlow</p>
    <p>© 2025 - All rights reserved</p>
    </div>
    """, unsafe_allow_html=True)

def display_augmentation_preview(image):
    """Display augmentation preview"""
    st.markdown('<div class="sub-header">🎨 Preview Data Augmentation</div>', unsafe_allow_html=True)
    
    st.info("""
    **Các phương pháp augmentation được áp dụng trong training:**
    - ✅ Resize về 224x224
    - ✅ Lật ngang ngẫu nhiên
    - ✅ Xoay ngẫu nhiên 90°
    - ✅ Dịch chuyển và phóng to/thu nhỏ (±10%)
    - ✅ Tăng cường độ sáng (±20%)
    - ✅ Tăng cường độ tương phản (±20%)
    - ✅ Chuẩn hóa với ImageNet mean/std
    """)
    
    if st.button("🔄 Xem ví dụ Augmentation"):
        processor = st.session_state.processor
        
        with st.spinner("Đang tạo augmented samples..."):
            augmented_samples = processor.get_augmentation_preview(image, num_samples=6)
        
        st.markdown("**Ảnh gốc vs Augmented:**")
        
        cols = st.columns(3)
        for idx, aug_img in enumerate(augmented_samples):
            with cols[idx % 3]:
                st.image(aug_img, caption=f"Augmented {idx+1}", use_column_width=True)

def main():
    """Main application"""
    # Load custom CSS
    load_custom_css()
    
    # Initialize session state
    init_session_state()
    
    # Initialize components
    initialize_components()
    
    # Display header
    display_header()
    
    # Sidebar settings
    settings = display_sidebar()
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["🔍 Phân tích", "📜 Lịch sử", "📚 Hướng dẫn"])
    
    with tab1:
        # Upload section
        uploaded_file = upload_image_section()
        
        if uploaded_file is not None:
            # Process and predict
            with st.spinner("⏳ Đang xử lý..."):
                results = process_and_predict(uploaded_file, settings)
            
            # Download results button
            if results:
                st.markdown("---")
                col1, col2, col3 = st.columns([1, 1, 1])
                with col2:
                    if st.button("💾 Lưu kết quả", use_container_width=True):
                        save_results(results, uploaded_file)
        else:
            st.info("👆 Vui lòng tải ảnh lên để bắt đầu phân tích")
    
    with tab2:
        display_history()
    
    with tab3:
        display_user_guide()
    
    # Footer
    display_footer()

def save_results(results, image_source):
    """Save prediction results"""
    try:
        # Create timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save prediction results as JSON
        result_filename = f"prediction_{timestamp}.json"
        result_path = os.path.join(config.PREDICTIONS_DIR, result_filename)
        
        # Prepare data
        save_data = {
            'timestamp': timestamp,
            'predicted_class': results['predicted_class_name'],
            'confidence': float(results['confidence']),
            'is_confident': results['is_confident'],
            'top_predictions': [
                {
                    'class': p['class_name'],
                    'probability': float(p['probability'])
                }
                for p in results['top_predictions']
            ]
        }
        
        with open(result_path, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)
        
        st.success(f"✅ Đã lưu kết quả vào: {result_filename}")
        
        # Provide download button
        with open(result_path, 'r', encoding='utf-8') as f:
            st.download_button(
                label="⬇️ Tải xuống kết quả (JSON)",
                data=f.read(),
                file_name=result_filename,
                mime='application/json'
            )
            
    except Exception as e:
        st.error(f"❌ Lỗi khi lưu kết quả: {str(e)}")

def display_user_guide():
    """Display user guide"""
    st.markdown('<div class="sub-header">📚 Hướng dẫn sử dụng</div>', unsafe_allow_html=True)
    
    st.markdown("""
    ### 🚀 Bắt đầu nhanh
    
    1. **Tải ảnh lên**
       - Click vào nút "Browse files" hoặc kéo thả ảnh vào vùng upload
       - Hỗ trợ định dạng: JPG, JPEG, PNG, BMP
       - Kích thước khuyến nghị: Tối thiểu 224x224 pixels
    
    2. **Chờ phân tích**
       - Hệ thống sẽ tự động xử lý và phân tích ảnh
       - Thời gian xử lý: 2-5 giây
    
    3. **Xem kết quả**
       - Tên bệnh được phát hiện
       - Độ tin cậy của dự đoán
       - Heatmap hiển thị vùng bệnh
       - Khuyến nghị xử lý
    
    ---
    
    ### 📸 Hướng dẫn chụp ảnh tốt
    
    #### ✅ NÊN:
    - Chụp ảnh trong điều kiện ánh sáng tốt (ban ngày, không quá chói)
    - Lá cây chiếm phần lớn khung hình
    - Focus rõ nét vào lá cây
    - Chụp cả mặt trước và mặt sau của lá
    - Nền đơn giản, tương phản với lá cây
    
    #### ❌ KHÔNG NÊN:
    - Chụp trong điều kiện ánh sáng yếu
    - Ảnh bị mờ, nhòe
    - Lá cây quá nhỏ trong khung hình
    - Nhiều lá chồng chéo lên nhau
    - Bóng đổ quá đậm
    
    ---
    
    ### 🎨 Giải thích các thành phần
    
    #### 1. Grad-CAM Heatmap
    - **Màu đỏ/vàng**: Vùng mà model chú ý nhiều nhất (có khả năng bị bệnh cao)
    - **Màu xanh lam/tím**: Vùng không có dấu hiệu bệnh
    - **Cường độ màu**: Thể hiện mức độ quan trọng của vùng đó trong quyết định
    
    #### 2. Đánh dấu vùng bệnh
    - **Hộp màu xanh lá**: Vùng được xác định có bệnh
    - **Số trong hộp**: Diện tích vùng bệnh (pixels)
    - Ngưỡng phát hiện có thể điều chỉnh trong sidebar
    
    #### 3. Biểu đồ xác suất
    - Hiển thị top 3-5 loại bệnh có xác suất cao nhất
    - Giúp đánh giá mức độ chắc chắn của dự đoán
    - Màu sắc thể hiện mức độ tin cậy
    
    ---
    
    ### ⚙️ Tùy chỉnh nâng cao
    
    **Trong Sidebar, bạn có thể điều chỉnh:**
    
    1. **Ngưỡng tin cậy tối thiểu** (0.0 - 1.0)
       - Mặc định: 0.5 (50%)
       - Cao hơn → Chỉ hiển thị kết quả chắc chắn
       - Thấp hơn → Hiển thị nhiều khả năng hơn
    
    2. **Độ đậm của heatmap** (0.0 - 1.0)
       - Mặc định: 0.4
       - Cao hơn → Heatmap nổi bật hơn
       - Thấp hơn → Nhìn rõ ảnh gốc hơn
    
    3. **Ngưỡng phát hiện vùng bệnh** (0.0 - 1.0)
       - Mặc định: 0.6
       - Cao hơn → Chỉ đánh dấu vùng rõ ràng
       - Thấp hơn → Đánh dấu nhiều vùng nghi ngờ
    
    ---
    
    ### 💡 Mẹo sử dụng hiệu quả
    
    1. **Chụp nhiều góc độ**
       - Chụp cả mặt trên và mặt dưới của lá
       - Chụp từ nhiều khoảng cách khác nhau
       - So sánh kết quả để có đánh giá chính xác hơn
    
    2. **Kiểm tra độ tin cậy**
       - Độ tin cậy > 80%: Kết quả rất đáng tin cậy
       - Độ tin cậy 50-80%: Nên kiểm tra thêm
       - Độ tin cậy < 50%: Cần chụp lại hoặc tham khảo chuyên gia
    
    3. **Lưu lịch sử**
       - Theo dõi xu hướng bệnh qua thời gian
       - Đánh giá hiệu quả biện pháp xử lý
       - Xuất dữ liệu để phân tích sau
    
    4. **Kết hợp quan sát thực tế**
       - Kết quả từ AI là tham khảo
       - Nên kết hợp với kinh nghiệm thực tế
       - Tham khảo chuyên gia khi cần thiết
    
    ---
    
    ### 🔬 Hiểu về Model
    
    **Model này sử dụng:**
    - **Kiến trúc**: Convolutional Neural Network (CNN)
    - **Framework**: TensorFlow/Keras
    - **Input**: Ảnh RGB 224x224 pixels
    - **Output**: Xác suất cho từng loại bệnh
    
    **Phương pháp phân tích:**
    1. **Tiền xử lý**: Chuẩn hóa ảnh theo chuẩn ImageNet
    2. **Trích xuất đặc trưng**: Các layer CNN học các pattern của bệnh
    3. **Phân loại**: Layer fully-connected đưa ra dự đoán cuối cùng
    4. **Grad-CAM**: Hiển thị vùng quan trọng trong quyết định
    
    ---
    
    ### ⚠️ Lưu ý quan trọng
    
    1. **Độ chính xác**
       - Model được train trên tập dữ liệu hạn chế
       - Độ chính xác phụ thuộc vào chất lượng ảnh đầu vào
       - Không thay thế được chẩn đoán của chuyên gia
    
    2. **Giới hạn**
       - Chỉ phát hiện các loại bệnh đã được train
       - Có thể nhầm lẫn với bệnh tương tự
       - Điều kiện thực tế có thể khác với dữ liệu train
    
    3. **Khuyến nghị**
       - Sử dụng như công cụ hỗ trợ, không phải công cụ duy nhất
       - Tham khảo chuyên gia nông nghiệp khi cần
       - Kết hợp với các phương pháp chẩn đoán khác
    
    ---
    
    ### 📊 Các loại bệnh có thể phát hiện
    """)
    
    # Display class names if available
    if st.session_state.class_names:
        num_cols = 3
        cols = st.columns(num_cols)
        for idx, class_name in enumerate(st.session_state.class_names):
            with cols[idx % num_cols]:
                st.markdown(f"- **{class_name}**")
    else:
        st.info("Danh sách các loại bệnh sẽ được hiển thị khi model được tải")
    
    st.markdown("""
    ---
    
    ### 🐛 Khắc phục sự cố
    
    **Vấn đề: Không tải được ảnh**
    - Kiểm tra định dạng file (JPG, PNG, BMP)
    - Kiểm tra kích thước file (không quá 10MB)
    - Thử chuyển đổi sang định dạng khác
    
    **Vấn đề: Kết quả không chính xác**
    - Chụp lại ảnh với chất lượng tốt hơn
    - Đảm bảo ánh sáng đầy đủ và đều
    - Lá cây chiếm ít nhất 50% khung hình
    - Thử điều chỉnh các tham số trong sidebar
    
    **Vấn đề: Độ tin cậy thấp**
    - Ảnh có thể không rõ nét
    - Bệnh chưa được train trong model
    - Điều kiện ảnh khác xa dữ liệu train
    - Thử chụp từ góc độ khác
    
    **Vấn đề: Grad-CAM không hiển thị**
    - Model có thể không có layer phù hợp
    - Thử tắt/bật trong sidebar
    - Làm mới trang và thử lại
    
    ---
    
    ### 📞 Hỗ trợ
    
    Nếu gặp vấn đề hoặc có câu hỏi:
    - 📧 Email: support@plantdisease.com
    - 🌐 Website: www.plantdisease.com
    - 📱 Hotline: 1800-xxxx
    
    ---
    
    ### 🔄 Cập nhật
    
    **Phiên bản 1.0.0** (30/01/2025)
    - ✅ Phát hiện bệnh cơ bản
    - ✅ Grad-CAM visualization
    - ✅ Đánh dấu vùng bệnh
    - ✅ Lưu lịch sử dự đoán
    - ✅ Export kết quả
    
    **Kế hoạch phát triển:**
    - 🔜 Hỗ trợ nhiều loại cây hơn
    - 🔜 Model quantization cho mobile
    - 🔜 API integration
    - 🔜 Multi-language support
    - 🔜 Batch processing
    """)

def create_demo_mode():
    """Create demo mode with sample predictions"""
    st.markdown('<div class="sub-header">🎭 Chế độ Demo</div>', unsafe_allow_html=True)
    
    st.info("""
    **Chế độ Demo** cho phép bạn xem các ví dụ dự đoán mẫu mà không cần tải ảnh lên.
    Điều này hữu ích để:
    - Hiểu cách hệ thống hoạt động
    - Xem các loại kết quả khác nhau
    - Thử nghiệm các tính năng
    """)
    
    demo_scenarios = [
        {
            'name': 'Lá khỏe mạnh',
            'description': 'Lá cây không có dấu hiệu bệnh',
            'expected_result': 'Healthy',
            'confidence': 0.95
        },
        {
            'name': 'Bệnh đốm lá',
            'description': 'Lá có các đốm nâu, đen',
            'expected_result': 'Leaf Spot',
            'confidence': 0.87
        },
        {
            'name': 'Bệnh héo rũ',
            'description': 'Lá bị héo, màu vàng',
            'expected_result': 'Wilt Disease',
            'confidence': 0.78
        }
    ]
    
    selected_demo = st.selectbox(
        "Chọn tình huống demo",
        [s['name'] for s in demo_scenarios]
    )
    
    scenario = next(s for s in demo_scenarios if s['name'] == selected_demo)
    
    st.markdown(f"""
    **Mô tả:** {scenario['description']}  
    **Kết quả dự kiến:** {scenario['expected_result']}  
    **Độ tin cậy dự kiến:** {scenario['confidence']:.1%}
    """)
    
    if st.button("▶️ Chạy Demo"):
        st.warning("⚠️ Chế độ demo cần ảnh mẫu. Vui lòng thêm ảnh vào thư mục assets/sample_images/")

# Add batch processing feature
def batch_processing_section():
    """Batch processing for multiple images"""
    st.markdown('<div class="sub-header">📦 Xử lý hàng loạt</div>', unsafe_allow_html=True)
    
    st.info("""
    **Chức năng xử lý hàng loạt** cho phép bạn:
    - Tải lên nhiều ảnh cùng lúc
    - Phân tích tất cả trong một lần chạy
    - Xuất kết quả tổng hợp
    - Tiết kiệm thời gian
    """)
    
    uploaded_files = st.file_uploader(
        "Chọn nhiều ảnh",
        type=config.SUPPORTED_FORMATS,
        accept_multiple_files=True
    )
    
    if uploaded_files:
        st.success(f"✅ Đã chọn {len(uploaded_files)} ảnh")
        
        if st.button("🚀 Bắt đầu xử lý hàng loạt"):
            process_batch(uploaded_files)

def process_batch(uploaded_files):
    """Process multiple images"""
    results_list = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for idx, file in enumerate(uploaded_files):
        status_text.text(f"Đang xử lý: {file.name} ({idx+1}/{len(uploaded_files)})")
        
        try:
            # Load and process
            processor = st.session_state.processor
            predictor = st.session_state.predictor
            
            image = processor.load_image(file)
            preprocessed = processor.preprocess_for_model(image)
            result = predictor.predict(preprocessed)
            
            results_list.append({
                'filename': file.name,
                'disease': result['predicted_class_name'],
                'confidence': result['confidence'],
                'status': '✅' if result['is_confident'] else '⚠️'
            })
            
        except Exception as e:
            results_list.append({
                'filename': file.name,
                'disease': 'Error',
                'confidence': 0.0,
                'status': '❌'
            })
            st.error(f"Lỗi xử lý {file.name}: {str(e)}")
        
        progress_bar.progress((idx + 1) / len(uploaded_files))
    
    status_text.text("✅ Hoàn thành!")
    
    # Display results
    st.markdown("### 📊 Kết quả tổng hợp")
    df_results = pd.DataFrame(results_list)
    st.dataframe(df_results, use_container_width=True)
    
    # Statistics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Tổng số ảnh", len(results_list))
    with col2:
        confident_count = sum(1 for r in results_list if r['status'] == '✅')
        st.metric("Kết quả tin cậy", confident_count)
    with col3:
        avg_conf = np.mean([r['confidence'] for r in results_list if r['confidence'] > 0])
        st.metric("Độ tin cậy TB", f"{avg_conf:.1%}")
    
    # Export results
    if st.button("💾 Xuất kết quả hàng loạt"):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"batch_results_{timestamp}.csv"
        filepath = os.path.join(config.OUTPUT_DIR, filename)
        df_results.to_csv(filepath, index=False, encoding='utf-8-sig')
        
        st.success(f"✅ Đã xuất: {filename}")
        st.download_button(
            label="⬇️ Tải xuống CSV",
            data=df_results.to_csv(index=False, encoding='utf-8-sig'),
            file_name=filename,
            mime='text/csv'
        )

# Main entry point
if __name__ == "__main__":
    main()