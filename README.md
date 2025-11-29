# 🤖 AI Vision Search Engine

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-red.svg)](https://pytorch.org)
[![YOLOv11](https://img.shields.io/badge/YOLOv11-Latest-green.svg)](https://ultralytics.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.49.1-orange.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Advanced AI-powered image search platform using YOLOv11 object detection with GPU acceleration, smart filtering, and modern UI.**

## 🚀 Features

- **🔍 Smart Object Detection**: YOLOv11-powered real-time object recognition
- **⚡ GPU Acceleration**: CUDA-optimized for high-performance inference
- **📤 Drag & Drop Upload**: Modern file upload with batch processing
- **🎯 Advanced Search**: Multi-criteria filtering with AND/OR logic
- **📊 Analytics Dashboard**: Real-time statistics and data visualization
- **🎨 Modern UI**: Professional dark theme with responsive design
- **💾 Metadata Management**: Efficient JSON-based data storage
- **📱 Mobile Friendly**: Responsive design for all devices

## 🏗️ Architecture

### System Overview
```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Frontend      │    │   Core Engine    │    │   Data Layer    │
│   (Streamlit)   │◄──►│   (YOLOv11)      │◄──►│   (JSON/Files)  │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│ • Upload UI     │    │ • Object Detection│    │ • Metadata      │
│ • Search UI     │    │ • GPU Processing  │    │ • Image Storage │
│ • Analytics UI  │    │ • Batch Inference │    │ • Config Files  │
│ • Results Grid  │    │ • Model Loading   │    │ • Cache System  │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

### Component Architecture

#### 🎯 **Core Components**

1. **Inference Engine** (`src/inference.py`)
   - YOLOv11 model initialization and management
   - GPU/CPU automatic detection and optimization
   - Batch processing for multiple images
   - Real-time object detection with confidence scoring

2. **Data Management** (`src/utils.py`)
   - Metadata serialization and deserialization
   - File system organization and cleanup
   - Search result caching and optimization
   - Statistics computation and aggregation

3. **Configuration** (`src/config.py`)
   - YAML-based configuration management
   - Model parameters and thresholds
   - File extension and path settings

4. **Web Interface** (`app.py`)
   - Streamlit-based responsive UI
   - Real-time progress tracking
   - Interactive search and filtering
   - Analytics dashboard with metrics

#### 🔄 **Data Flow**

```mermaid
graph TD
    A[Image Upload] --> B[YOLOv11 Processing]
    B --> C[Object Detection]
    C --> D[Metadata Generation]
    D --> E[JSON Storage]
    E --> F[Search Index]
    F --> G[Query Processing]
    G --> H[Results Display]
    
    I[Configuration] --> B
    J[GPU/CPU Detection] --> B
    K[Batch Processing] --> C
    L[Analytics Engine] --> H
```

## 🛠️ Technology Stack

### **AI/ML Framework**
- **YOLOv11**: State-of-the-art object detection model
- **PyTorch**: Deep learning framework with CUDA support
- **Ultralytics**: YOLOv11 implementation and utilities
- **CUDA**: GPU acceleration for high-performance inference

### **Backend Technologies**
- **Python 3.12**: Core programming language
- **NumPy**: Numerical computing and array operations
- **Pandas**: Data manipulation and analysis
- **PIL/Pillow**: Image processing and manipulation
- **PyYAML**: Configuration file management

### **Frontend & UI**
- **Streamlit**: Web application framework
- **HTML/CSS**: Custom styling and responsive design
- **JavaScript**: Interactive UI components
- **Plotly**: Data visualization (optional)

### **Data & Storage**
- **JSON**: Metadata storage and serialization
- **Base64**: Image encoding for web display
- **File System**: Organized data structure
- **Caching**: Performance optimization

## 📁 Project Structure

```
yolo-image-search-engine/
├── 📁 src/                     # Core application modules
│   ├── 🐍 inference.py         # YOLOv11 inference engine
│   ├── 🐍 utils.py             # Utility functions
│   └── 🐍 config.py            # Configuration management
├── 📁 configs/                 # Configuration files
│   └── 📄 default.yaml         # Default settings
├── 📁 data/                    # Data storage
│   └── 📁 processed/           # Processed metadata
├── 🐍 app.py                   # Main Streamlit application
├── 📄 requirements.txt         # Python dependencies
├── 🤖 yolo11m.pt              # YOLOv11 model weights
└── 📖 README.md               # Project documentation
```

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.11 or 3.12
- NVIDIA GPU with CUDA support (optional but recommended)
- 8GB+ RAM
- 2GB+ storage space

### 1. Clone Repository
```bash
git clone https://github.com/SHAIKH-AKBAR-ALI/yolo-image-search-engine.git
cd yolo-image-search-engine
```

### 2. Create Virtual Environment
```bash
# Using venv
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows

# Using conda
conda create -n yolo-search python=3.12 -y
conda activate yolo-search
```

### 3. Install Dependencies

#### For CPU-only:
```bash
pip install -r requirements.txt
```

#### For GPU acceleration:
```bash
# Install PyTorch with CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install other dependencies
pip install -r requirements.txt
```

### 4. Verify Installation
```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

## 🚀 Usage

### 1. Start the Application
```bash
streamlit run app.py
```

### 2. Access the Interface
Open your browser and navigate to `http://localhost:8501`

### 3. Processing Images

#### **Option A: Directory Processing**
1. Select "📁 Directory Processing"
2. Enter the path to your image directory
3. Configure model settings (confidence threshold, batch size)
4. Click "🚀 Start Processing"

#### **Option B: Drag & Drop Upload**
1. Select "📤 Drag & Drop Upload"
2. Drag images or click to browse
3. Configure processing parameters
4. Click "🚀 Process Uploaded Images"

#### **Option C: Load Existing Data**
1. Select "📋 Load Existing Data"
2. Enter path to metadata JSON file
3. Click "📥 Load Data"

### 4. Search & Filter
1. Navigate to "🔍 Search & Filter" tab
2. Select object classes to search for
3. Choose search logic (AND/OR)
4. Set confidence thresholds
5. Apply count filters (optional)
6. Click "🚀 Search Images"

### 5. Analytics
1. Go to "📊 Analytics" tab
2. View class distribution statistics
3. Analyze confidence score metrics
4. Export data tables

## 🔧 Configuration

### Model Configuration (`configs/default.yaml`)
```yaml
model:
  yolo_model: "yolo11m.pt"
  conf_threshold: 0.3

data:
  image_extension: [".jpg", ".jpeg", ".png"]
```

### Environment Variables
```bash
# Optional: Set CUDA device
export CUDA_VISIBLE_DEVICES=0

# Optional: Set model cache directory
export TORCH_HOME=/path/to/model/cache
```

## 📊 Performance Metrics

### **Hardware Requirements**
| Component | Minimum | Recommended |
|-----------|---------|-------------|
| CPU | 4 cores | 8+ cores |
| RAM | 8GB | 16GB+ |
| GPU | GTX 1060 | RTX 3070+ |
| Storage | 2GB | 10GB+ |

### **Processing Speed**
| Hardware | Images/Second | Batch Size |
|----------|---------------|------------|
| CPU Only | 0.5-1.0 | 1-4 |
| GTX 1660 | 3-5 | 8-16 |
| RTX 3070 | 8-12 | 16-32 |
| RTX 4090 | 15-25 | 32-64 |

## 🤝 Contributing

We welcome contributions! Please follow these steps:

1. **Fork the repository**
2. **Create a feature branch**
   ```bash
   git checkout -b feature/amazing-feature
   ```
3. **Commit your changes**
   ```bash
   git commit -m 'Add amazing feature'
   ```
4. **Push to the branch**
   ```bash
   git push origin feature/amazing-feature
   ```
5. **Open a Pull Request**

### Development Setup
```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
python -m pytest tests/

# Format code
black src/ app.py
isort src/ app.py
```

## 📝 API Reference

### Core Classes

#### `YOLOv11Inference`
```python
class YOLOv11Inference:
    def __init__(self, model_name: str, device: str = None)
    def process_image(self, image_path: str) -> dict
    def process_directory(self, directory: str) -> list
```

#### Key Methods
- `process_image()`: Process single image and return detections
- `process_directory()`: Batch process all images in directory
- `save_metadata()`: Save detection results to JSON
- `load_metadata()`: Load existing metadata from JSON

## 🐛 Troubleshooting

### Common Issues

#### **CUDA Not Available**
```bash
# Check NVIDIA driver
nvidia-smi

# Reinstall PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

#### **Out of Memory Error**
- Reduce batch size in processing options
- Use smaller model variant (yolo11n.pt instead of yolo11m.pt)
- Process images individually

#### **Slow Processing**
- Enable GPU acceleration
- Increase batch size for GPU processing
- Use SSD storage for faster I/O

#### **Import Errors**
```bash
# Reinstall dependencies
pip install --force-reinstall -r requirements.txt
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

**SHAIKH AKBAR ALI**
- 🎓 Data Scientist | AI Engineer
- 💼 LinkedIn: [Your LinkedIn Profile]
- 📧 Email: [Your Email]
- 🌐 Portfolio: [Your Portfolio Website]

## 🙏 Acknowledgments

- **Ultralytics** for the YOLOv11 implementation
- **Streamlit** for the amazing web framework
- **PyTorch** team for the deep learning framework
- **NVIDIA** for CUDA support
- **Open Source Community** for continuous inspiration

## 📈 Roadmap

- [ ] **Real-time Video Processing**
- [ ] **Custom Model Training Interface**
- [ ] **Cloud Storage Integration**
- [ ] **REST API Development**
- [ ] **Mobile App Version**
- [ ] **Multi-language Support**
- [ ] **Advanced Analytics Dashboard**
- [ ] **Batch Export Features**

---

<div align="center">

**⭐ Star this repository if you found it helpful!**

[Report Bug](https://github.com/SHAIKH-AKBAR-ALI/yolo-image-search-engine/issues) • [Request Feature](https://github.com/SHAIKH-AKBAR-ALI/yolo-image-search-engine/issues) • [Documentation](https://github.com/SHAIKH-AKBAR-ALI/yolo-image-search-engine/wiki)

</div>