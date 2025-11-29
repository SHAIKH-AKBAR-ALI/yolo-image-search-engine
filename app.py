import streamlit as st
import sys
import time
import os
import tempfile
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import base64
import json
import io
from pathlib import Path
from datetime import datetime
from src.inference import YOLOv11Inference
from src.utils import save_metadata, load_metadata, get_unique_classes_counts

# Add project root to the system path
sys.path.append(str(Path(__file__).parent))

# Page configuration
st.set_page_config(
    page_title="🤖 AI Vision Search Pro",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

def img_to_base64(image: Image.Image) -> str:
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode()

def init_session_state():
    session_defaults = {
        "metadata": None,
        "unique_classes": [],
        "count_options": {},
        "search_results": [],
        "search_params": {
            "search_mode": "🔄 Any of selected classes (OR)",
            "selected_classes": [],
            "thresholds": {},
            "confidence_filter": 0.0
        },
        "show_boxes": True,
        "grid_columns": 3,
        "highlight_matches": True,
        "current_page": 1,
        "results_per_page": 12
    }

    for key, value in session_defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

def create_professional_sidebar():
    with st.sidebar:
        # Developer Profile
        st.markdown("""
        <div style='text-align: center; padding: 25px; background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); 
             border-radius: 20px; margin-bottom: 20px; box-shadow: 0 10px 40px rgba(0,0,0,0.2);'>
            <div style='width: 80px; height: 80px; border-radius: 50%; background: linear-gradient(135deg, #ff6b6b, #4ecdc4); 
                 margin: 0 auto 15px; display: flex; align-items: center; justify-content: center; font-size: 2rem;
                 box-shadow: 0 4px 15px rgba(0,0,0,0.3);'>
                👨💻
            </div>
            <h2 style='color: #ffffff; margin: 0; font-size: 1.3em; font-weight: 700; text-shadow: 0 2px 4px rgba(0,0,0,0.5);'>SHAIKH AKBAR ALI</h2>
            <p style='color: #e8eaf6; margin: 8px 0; font-style: italic; font-weight: 400;'>Data Scientist | AI Engineer</p>
            <div style='display: flex; justify-content: center; gap: 8px; margin-top: 15px; flex-wrap: wrap;'>
                <span style='background: linear-gradient(135deg, #ff6b6b, #ee5a52); color: #ffffff; padding: 6px 14px; border-radius: 20px; font-size: 0.8em; font-weight: 600;
                     box-shadow: 0 3px 10px rgba(255, 107, 107, 0.4);'>🎓 ML Expert</span>
                <span style='background: linear-gradient(135deg, #4ecdc4, #44a08d); color: #ffffff; padding: 6px 14px; border-radius: 20px; font-size: 0.8em; font-weight: 600;
                     box-shadow: 0 3px 10px rgba(78, 205, 196, 0.4);'>🚀 AI Innovator</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # GPU Status
        import torch
        gpu_available = torch.cuda.is_available()
        if gpu_available:
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            gpu_status = f"✅ {gpu_name}"
            gpu_details = f"Memory: {gpu_memory:.1f}GB"
            gpu_color = "#4CAF50"
        else:
            gpu_status = "❌ CPU Only"
            gpu_details = "GPU acceleration unavailable"
            gpu_color = "#FF5722"
        
        st.markdown(f"""
        <div style='background: {gpu_color}; padding: 15px; border-radius: 12px; color: white; margin: 15px 0;
             box-shadow: 0 4px 15px rgba(0,0,0,0.1);'>
            <div style='display: flex; align-items: center; margin-bottom: 8px;'>
                <span style='font-size: 1.2em; margin-right: 8px;'>🖥️</span>
                <strong>Compute Engine</strong>
            </div>
            <div style='font-size: 0.9em; opacity: 0.9;'>{gpu_status}</div>
            <div style='font-size: 0.8em; opacity: 0.8; margin-top: 4px;'>{gpu_details}</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Tech Stack
        st.markdown("### 🚀 Technology Stack")
        
        tech_categories = {
            "🤖 AI/ML": ["YOLOv11", "PyTorch", "Ultralytics", "CUDA"],
            "🐍 Backend": ["Python 3.12", "NumPy", "Pandas", "PIL"],
            "🎨 Frontend": ["Streamlit", "HTML/CSS", "JavaScript"],
            "📊 Data": ["JSON", "Base64", "File System"]
        }
        
        for category, technologies in tech_categories.items():
            with st.expander(category, expanded=False):
                for tech in technologies:
                    st.markdown(f"• {tech}")
        
        # Project Stats
        if st.session_state.metadata:
            st.markdown("### 📈 Project Statistics")
            total_images = len(st.session_state.metadata)
            total_objects = sum(item['total_objects'] for item in st.session_state.metadata)
            unique_classes = len(st.session_state.unique_classes)
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("📊 Images", total_images)
                st.metric("🏷️ Classes", unique_classes)
            with col2:
                st.metric("🎯 Objects", total_objects)
                st.metric("📈 Avg/Image", f"{total_objects/total_images:.1f}")

def create_professional_header():
    st.markdown("""
    <div style='background: linear-gradient(135deg, #1a1a2e, #16213e, #0f3460); padding: 50px 30px; border-radius: 20px; margin-bottom: 30px; color: white; box-shadow: 0 15px 50px rgba(0,0,0,0.3); text-align: center;'>
        <h1 style='margin: 0; font-size: 3.5rem; font-weight: 800; color: white;'>🤖 AI Vision Search Pro</h1>
        <p style='font-size: 1.4rem; margin: 20px 0; color: #e8eaf6; font-weight: 300;'>Advanced Object Detection & Intelligent Search Platform</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Feature badges as separate components
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #ff6b6b, #ee5a52); padding: 15px; border-radius: 15px; text-align: center; margin: 10px 0; box-shadow: 0 5px 15px rgba(255, 107, 107, 0.3);'>
            <span style='color: white; font-weight: 600;'>⚡ GPU Accelerated</span>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #4ecdc4, #44a08d); padding: 15px; border-radius: 15px; text-align: center; margin: 10px 0; box-shadow: 0 5px 15px rgba(78, 205, 196, 0.3);'>
            <span style='color: white; font-weight: 600;'>🔍 Smart Search</span>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #a8edea, #fed6e3); padding: 15px; border-radius: 15px; text-align: center; margin: 10px 0; box-shadow: 0 5px 15px rgba(168, 237, 234, 0.3);'>
            <span style='color: #2c3e50; font-weight: 600;'>🎨 Modern UI</span>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #ffecd2, #fcb69f); padding: 15px; border-radius: 15px; text-align: center; margin: 10px 0; box-shadow: 0 5px 15px rgba(255, 236, 210, 0.3);'>
            <span style='color: #2c3e50; font-weight: 600;'>📊 Analytics</span>
        </div>
        """, unsafe_allow_html=True)

def create_professional_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    .stApp {
        font-family: 'Inter', sans-serif;
        background: #000000;
    }
    
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    .image-card {
        border-radius: 16px;
        overflow: hidden;
        box-shadow: 0 8px 32px rgba(0,0,0,0.12);
        transition: all 0.4s ease;
        margin-bottom: 24px;
        background: white;
        border: 1px solid rgba(255,255,255,0.3);
    }
    
    .image-card:hover {
        transform: translateY(-8px) scale(1.02);
        box-shadow: 0 20px 60px rgba(0,0,0,0.2);
    }
    
    .image-container {
        position: relative;
        width: 100%;
        aspect-ratio: 4/3;
        overflow: hidden;
    }
    
    .image-container img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        transition: transform 0.3s ease;
    }
    
    .image-card:hover .image-container img {
        transform: scale(1.05);
    }
    
    .meta-overlay {
        padding: 16px;
        background: linear-gradient(135deg, rgba(0,0,0,0.9), rgba(0,0,0,0.7));
        color: white;
        font-size: 14px;
        line-height: 1.5;
        font-weight: 500;
        position: relative;
    }
    
    .meta-overlay::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: linear-gradient(90deg, #667eea, #764ba2);
    }
    
    .stButton > button {
        border-radius: 12px;
        border: none;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.15);
    }
    
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #ff6b6b 0%, #4ecdc4 100%);
        color: white;
        border: none;
    }
    
    .stFileUploader > div {
        border-radius: 16px;
        border: 3px dashed #ff6b6b;
        background: linear-gradient(135deg, #fff5f5, #f0fdfd);
        transition: all 0.3s ease;
    }
    
    .stFileUploader > div:hover {
        border-color: #4ecdc4;
        background: linear-gradient(135deg, #fff0f0, #edfcfc);
    }
    
    .stProgress > div > div {
        background: linear-gradient(90deg, #ff6b6b, #4ecdc4);
        border-radius: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

def create_simple_analytics():
    if not st.session_state.metadata:
        return
    
    st.markdown("## 📊 Analytics Dashboard")
    
    # Basic statistics
    df_data = []
    for item in st.session_state.metadata:
        for detection in item['detections']:
            df_data.append({
                'image': Path(item['image_path']).name,
                'class': detection['class'],
                'confidence': detection['confidence'],
                'total_objects': item['total_objects']
            })
    
    if not df_data:
        st.warning("No detection data available for analytics.")
        return
    
    df = pd.DataFrame(df_data)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### 🏷️ Top Classes")
        class_counts = df['class'].value_counts().head(10)
        for cls, count in class_counts.items():
            st.write(f"**{cls}**: {count}")
    
    with col2:
        st.markdown("### 📊 Confidence Stats")
        st.write(f"**Average**: {df['confidence'].mean():.3f}")
        st.write(f"**Median**: {df['confidence'].median():.3f}")
        st.write(f"**Min**: {df['confidence'].min():.3f}")
        st.write(f"**Max**: {df['confidence'].max():.3f}")
    
    with col3:
        st.markdown("### 📈 Detection Stats")
        st.write(f"**Total Detections**: {len(df)}")
        st.write(f"**Unique Classes**: {df['class'].nunique()}")
        st.write(f"**Images Processed**: {df['image'].nunique()}")
        st.write(f"**Avg per Image**: {len(df)/df['image'].nunique():.1f}")
    
    # Class distribution table
    st.markdown("### 📋 Class Distribution")
    class_stats = df.groupby('class').agg({
        'confidence': ['count', 'mean', 'min', 'max']
    }).round(3)
    class_stats.columns = ['Count', 'Avg Confidence', 'Min Confidence', 'Max Confidence']
    st.dataframe(class_stats, use_container_width=True)

# Initialize
init_session_state()
create_professional_css()
create_professional_sidebar()
create_professional_header()

# Main Content
tab1, tab2, tab3 = st.tabs(["🚀 Process Images", "🔍 Search & Filter", "📊 Analytics"])

with tab1:
    st.markdown("## 🚀 Image Processing")
    
    processing_option = st.radio(
        "Choose processing method:",
        ("📁 Directory Processing", "📤 Drag & Drop Upload", "📋 Load Existing Data"),
        horizontal=True
    )
    
    if processing_option == "📁 Directory Processing":
        col1, col2 = st.columns(2)
        
        with col1:
            image_dir = st.text_input("📂 Image Directory:", placeholder="path/to/images")
        with col2:
            model_path = st.text_input("🤖 Model Path:", value="yolo11m.pt")
        
        col3, col4 = st.columns(2)
        with col3:
            confidence_threshold = st.slider("🎯 Confidence:", 0.1, 1.0, 0.3, 0.05)
        with col4:
            batch_size = st.selectbox("📦 Batch Size:", [1, 4, 8, 16], index=1)
        
        if st.button("🚀 Start Processing", type="primary", use_container_width=True):
            if image_dir:
                try:
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    with st.spinner("🔄 Loading model..."):
                        inferencer = YOLOv11Inference(model_path)
                        status_text.success("✅ Model loaded!")
                    
                    with st.spinner("🔍 Processing images..."):
                        metadata = inferencer.process_directory(image_dir)
                        progress_bar.progress(1.0)
                        
                        if metadata:
                            metadata_path = save_metadata(metadata, image_dir)
                            st.success(f"🎉 Processed {len(metadata)} images!")
                            st.info(f"📁 Saved to: {metadata_path}")
                            
                            st.session_state.metadata = metadata
                            st.session_state.unique_classes, st.session_state.count_options = get_unique_classes_counts(metadata)
                            
                            # Quick stats
                            total_objects = sum(item['total_objects'] for item in metadata)
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("📊 Images", len(metadata))
                            with col2:
                                st.metric("🎯 Objects", total_objects)
                            with col3:
                                st.metric("🏷️ Classes", len(st.session_state.unique_classes))
                            with col4:
                                st.metric("📈 Avg/Image", f"{total_objects/len(metadata):.1f}")
                        else:
                            st.warning("⚠️ No images processed.")
                            
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
            else:
                st.warning("⚠️ Enter directory path.")
    
    elif processing_option == "📤 Drag & Drop Upload":
        st.markdown("""
        <div style='text-align: center; padding: 40px; border: 3px dashed #667eea; 
             border-radius: 20px; background: linear-gradient(135deg, #f8f9ff, #e8f0ff); margin: 20px 0;'>
            <div style='font-size: 4rem; margin-bottom: 20px;'>📤</div>
            <h3 style='color: #667eea;'>Drag & Drop Your Images</h3>
            <p style='color: #6c757d;'>Supports JPG, JPEG, PNG • Multiple files allowed</p>
        </div>
        """, unsafe_allow_html=True)
        
        uploaded_files = st.file_uploader(
            "Choose files", type=['jpg', 'jpeg', 'png'], 
            accept_multiple_files=True, label_visibility="collapsed"
        )
        
        if uploaded_files:
            col1, col2 = st.columns(2)
            with col1:
                model_path = st.text_input("🤖 Model:", "yolo11m.pt")
            with col2:
                confidence_threshold = st.slider("🎯 Confidence:", 0.1, 1.0, 0.3, 0.05)
            
            st.write(f"📊 **Files**: {len(uploaded_files)} images")
            
            if len(uploaded_files) <= 4:
                with st.expander("👀 Preview", expanded=True):
                    cols = st.columns(min(4, len(uploaded_files)))
                    for i, file in enumerate(uploaded_files[:4]):
                        with cols[i]:
                            st.image(Image.open(file), caption=file.name, use_column_width=True)
            
            if st.button("🚀 Process Files", type="primary", use_container_width=True):
                try:
                    temp_dir = tempfile.mkdtemp()
                    temp_paths = []
                    
                    for file in uploaded_files:
                        temp_path = os.path.join(temp_dir, file.name)
                        with open(temp_path, "wb") as f:
                            f.write(file.getbuffer())
                        temp_paths.append(temp_path)
                    
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    with st.spinner("🔄 Processing..."):
                        inferencer = YOLOv11Inference(model_path)
                        metadata = []
                        
                        for i, temp_path in enumerate(temp_paths):
                            status_text.text(f"Processing {uploaded_files[i].name}...")
                            try:
                                result = inferencer.process_image(temp_path)
                                metadata.append(result)
                            except Exception as e:
                                st.warning(f"⚠️ Error: {uploaded_files[i].name}")
                            progress_bar.progress((i + 1) / len(temp_paths))
                        
                        if metadata:
                            metadata_path = save_metadata(metadata, "uploaded_images")
                            st.success(f"🎉 Processed {len(metadata)} images!")
                            st.session_state.metadata = metadata
                            st.session_state.unique_classes, st.session_state.count_options = get_unique_classes_counts(metadata)
                        
                        # Cleanup
                        for temp_path in temp_paths:
                            os.unlink(temp_path)
                        os.rmdir(temp_dir)
                        
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
    
    else:  # Load Existing
        metadata_path = st.text_input("📄 Metadata Path:", placeholder="path/to/metadata.json")
        
        if st.button("📥 Load Data", type="primary", use_container_width=True):
            if metadata_path:
                try:
                    with st.spinner("📥 Loading..."):
                        metadata = load_metadata(metadata_path)
                        st.session_state.metadata = metadata
                        st.session_state.unique_classes, st.session_state.count_options = get_unique_classes_counts(metadata)
                        st.success(f"✅ Loaded {len(metadata)} images!")
                        
                        # Stats
                        total_objects = sum(item['total_objects'] for item in metadata)
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("📊 Images", len(metadata))
                        with col2:
                            st.metric("🎯 Objects", total_objects)
                        with col3:
                            st.metric("🏷️ Classes", len(st.session_state.unique_classes))
                        with col4:
                            st.metric("📈 Avg/Image", f"{total_objects/len(metadata):.1f}")
                            
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
            else:
                st.warning("⚠️ Enter metadata path.")

with tab2:
    if st.session_state.metadata:
        st.markdown("## 🔍 Advanced Search")
        
        # Search controls
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            st.session_state.search_params["search_mode"] = st.radio(
                "🎯 Search Logic:",
                ("🔄 Any of selected classes (OR)", "🎯 All selected classes (AND)"),
                horizontal=True
            )
        
        with col2:
            st.session_state.search_params["confidence_filter"] = st.slider(
                "🎚️ Min Confidence:", 0.0, 1.0, 0.0, 0.05
            )
        
        with col3:
            sort_by = st.selectbox("📊 Sort:", ["confidence", "class_count", "filename"])
        
        # Class selection
        st.session_state.search_params["selected_classes"] = st.multiselect(
            "🏷️ Select Classes:", options=st.session_state.unique_classes
        )
        
        # Thresholds
        if st.session_state.search_params["selected_classes"]:
            st.markdown("### 🎛️ Count Filters")
            cols = st.columns(len(st.session_state.search_params["selected_classes"]))
            for i, cls in enumerate(st.session_state.search_params["selected_classes"]):
                with cols[i]:
                    st.session_state.search_params["thresholds"][cls] = st.selectbox(
                        f"Max {cls}:", options=["None"] + st.session_state.count_options[cls]
                    )
        
        # Action buttons
        col1, col2, col3 = st.columns(3)
        with col1:
            search_button = st.button("🚀 Search", type="primary", use_container_width=True)
        with col2:
            if st.button("🔄 Clear", use_container_width=True):
                st.session_state.search_params["selected_classes"] = []
                st.session_state.search_params["thresholds"] = {}
                st.rerun()
        with col3:
            if st.session_state.search_results:
                results_data = {
                    "results": st.session_state.search_results,
                    "timestamp": datetime.now().isoformat()
                }
                st.download_button(
                    "📥 Export", 
                    data=json.dumps(results_data, indent=2),
                    file_name=f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True
                )
        
        # Search logic
        if search_button and st.session_state.search_params["selected_classes"]:
            with st.spinner("🔍 Searching..."):
                results = []
                search_params = st.session_state.search_params
                
                for item in st.session_state.metadata:
                    class_matches = {}
                    
                    for cls in search_params["selected_classes"]:
                        class_detections = [d for d in item['detections'] 
                                          if d['class'] == cls and d['confidence'] >= search_params["confidence_filter"]]
                        class_count = len(class_detections)
                        
                        threshold = search_params["thresholds"].get(cls, "None")
                        if threshold == "None":
                            class_matches[cls] = (class_count >= 1)
                        else:
                            class_matches[cls] = (class_count >= 1 and class_count <= int(threshold))
                    
                    if search_params["search_mode"] == "🔄 Any of selected classes (OR)":
                        matches = any(class_matches.values())
                    else:
                        matches = all(class_matches.values())
                    
                    if matches:
                        results.append(item)
                
                st.session_state.search_results = results
                st.session_state.current_page = 1
        
        # Display results
        if st.session_state.search_results:
            results = st.session_state.search_results
            search_params = st.session_state.search_params
            
            st.markdown(f"""
            <div style='background: linear-gradient(135deg, #4CAF50, #45a049); 
                 padding: 20px; border-radius: 16px; margin: 20px 0; text-align: center; color: white;'>
                <h2 style='margin: 0;'>🎉 Found {len(results)} matching images!</h2>
                <p style='margin: 8px 0; opacity: 0.9;'>
                    Classes: {', '.join(search_params["selected_classes"])}
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # Display controls
            with st.expander("🎨 Display Options", expanded=True):
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.session_state.show_boxes = st.checkbox("📱 Boxes", st.session_state.show_boxes)
                with col2:
                    st.session_state.grid_columns = st.slider("📏 Columns", 2, 6, st.session_state.grid_columns)
                with col3:
                    st.session_state.highlight_matches = st.checkbox("✨ Highlight", st.session_state.highlight_matches)
            
            # Results grid
            grid_cols = st.columns(st.session_state.grid_columns)
            
            for idx, result in enumerate(results[:st.session_state.results_per_page]):
                col_idx = idx % st.session_state.grid_columns
                
                with grid_cols[col_idx]:
                    try:
                        if not Path(result["image_path"]).exists():
                            st.warning(f"⚠️ Missing: {Path(result['image_path']).name}")
                            continue
                        
                        img = Image.open(result["image_path"])
                        draw = ImageDraw.Draw(img)
                        
                        if st.session_state.show_boxes:
                            try:
                                font = ImageFont.truetype("arial.ttf", 14)
                            except:
                                font = ImageFont.load_default()
                            
                            for det in result['detections']:
                                if det['confidence'] < search_params["confidence_filter"]:
                                    continue
                                
                                cls = det['class']
                                bbox = det['bbox']
                                
                                if cls in search_params["selected_classes"]:
                                    color = "#00FF00"
                                    thickness = 3
                                elif not st.session_state.highlight_matches:
                                    color = "#888888"
                                    thickness = 2
                                else:
                                    continue
                                
                                draw.rectangle(bbox, outline=color, width=thickness)
                                
                                if cls in search_params["selected_classes"] or not st.session_state.highlight_matches:
                                    label = f"{cls} {det['confidence']:.2f}"
                                    text_bbox = draw.textbbox((0, 0), label, font=font)
                                    text_width = text_bbox[2] - text_bbox[0]
                                    text_height = text_bbox[3] - text_bbox[1]
                                    
                                    draw.rectangle(
                                        [bbox[0], bbox[1] - text_height - 8, bbox[0] + text_width + 8, bbox[1]],
                                        fill=color
                                    )
                                    draw.text(
                                        (bbox[0] + 4, bbox[1] - text_height - 4),
                                        label, fill="white", font=font
                                    )
                        
                        # Metadata
                        matching_classes = [k for k, v in result['class_counts'].items() 
                                          if k in search_params["selected_classes"]]
                        metadata_text = ", ".join([f"{k}: {result['class_counts'][k]}" for k in matching_classes])
                        
                        # Display card
                        st.markdown(f"""
                        <div class="image-card">
                            <div class="image-container">
                                <img src="data:image/png;base64,{img_to_base64(img)}">
                            </div>
                            <div class="meta-overlay">
                                <div style='display: flex; justify-content: space-between; margin-bottom: 8px;'>
                                    <strong>📷 {Path(result['image_path']).name}</strong>
                                    <span style='background: rgba(255,255,255,0.2); padding: 2px 8px; border-radius: 10px; font-size: 0.8em;'>
                                        {result['total_objects']} objects
                                    </span>
                                </div>
                                <div style='font-size: 0.9em; opacity: 0.9;'>
                                    🎯 {metadata_text if metadata_text else "No matches"}
                                </div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                        
                    except Exception as e:
                        st.error(f"❌ Error: {Path(result['image_path']).name}")
    else:
        st.info("📋 Process images first to enable search.")

with tab3:
    if st.session_state.metadata:
        create_simple_analytics()
    else:
        st.info("📊 Analytics available after processing images.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; padding: 30px; background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%); 
     border-radius: 20px; color: white; margin-top: 40px; box-shadow: 0 10px 40px rgba(0,0,0,0.3);'>
    <div style='font-size: 2rem; margin-bottom: 15px; text-shadow: 0 2px 4px rgba(0,0,0,0.5);'>🤖</div>
    <h3 style='margin: 0; font-size: 1.5em; color: #ffffff; text-shadow: 0 2px 4px rgba(0,0,0,0.5);'>AI Vision Search Pro</h3>
    <p style='margin: 10px 0; color: #e8eaf6; font-weight: 500;'>Developed by <strong>SHAIKH AKBAR ALI</strong></p>
    <p style='margin: 5px 0; font-size: 0.9em; color: #c5cae9;'>
        YOLOv11 • Streamlit • PyTorch • Computer Vision
    </p>
    <div style='margin-top: 20px; display: flex; justify-content: center; gap: 12px; flex-wrap: wrap;'>
        <span style='background: linear-gradient(135deg, #ff6b6b, #ee5a52); color: #ffffff; padding: 10px 18px; border-radius: 25px; font-weight: 600;
             box-shadow: 0 4px 15px rgba(255, 107, 107, 0.4);'>🚀 Production Ready</span>
        <span style='background: linear-gradient(135deg, #4ecdc4, #44a08d); color: #ffffff; padding: 10px 18px; border-radius: 25px; font-weight: 600;
             box-shadow: 0 4px 15px rgba(78, 205, 196, 0.4);'>⚡ GPU Accelerated</span>
        <span style='background: linear-gradient(135deg, #ffecd2, #fcb69f); color: #2c3e50; padding: 10px 18px; border-radius: 25px; font-weight: 600;
             box-shadow: 0 4px 15px rgba(255, 236, 210, 0.4);'>📊 Analytics Enabled</span>
    </div>
</div>
""", unsafe_allow_html=True)