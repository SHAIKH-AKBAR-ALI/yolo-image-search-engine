from ultralytics import YOLO
from pathlib import Path
import torch
# from PIL import Image
# import numpy
from src.config import load_config

class YOLOv11Inference:
    def __init__(self, model_name, device=None):
        # Force CUDA if available
        if torch.cuda.is_available():
            self.device = 'cuda:0'
            torch.cuda.set_device(0)
            print(f"FORCING GPU USAGE: {torch.cuda.get_device_name(0)}")
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        else:
            self.device = 'cpu'
            print("CUDA not available, using CPU")
        
        print(f"Using device: {self.device}")
        
        # Load model and force to GPU
        self.model = YOLO(model_name)
        if self.device.startswith('cuda'):
            self.model.to(self.device)
            # Double check model is on GPU
            print(f"Model on GPU: {next(self.model.model.parameters()).is_cuda}")
            print(f"Model device: {next(self.model.model.parameters()).device}")
        else:
            print("Model on CPU")

        # loading config from default.yaml
        config = load_config()
        self.conf_threshold = config["model"]["conf_threshold"]
        self.extensions = config["data"]["image_extension"]

    def process_image(self, image_path):
        # Monitor GPU memory if using CUDA
        if self.device == 'cuda':
            torch.cuda.empty_cache()  # Clear cache before inference
            memory_before = torch.cuda.memory_allocated() / 1024**2  # MB
        
        # Force GPU inference
        if self.device.startswith('cuda'):
            torch.cuda.empty_cache()
            results = self.model.predict(
                source=image_path,
                conf=self.conf_threshold,
                device=0,  # Force GPU device 0
                verbose=False,
                half=True  # Use FP16 for GPU speedup
            )
            print(f"Inference completed on GPU device: {torch.cuda.current_device()}")
        else:
            results = self.model.predict(
                source=image_path,
                conf=self.conf_threshold,
                device='cpu',
                verbose=False
            )
        
        # Monitor GPU memory after inference
        if self.device == 'cuda':
            memory_after = torch.cuda.memory_allocated() / 1024**2  # MB
            print(f"GPU Memory: {memory_before:.1f}MB -> {memory_after:.1f}MB (+{memory_after-memory_before:.1f}MB)")

        # process results
        detection = []
        class_counts = {}

        for result in results:
            for box in result.boxes:
                cls = result.names[int(box.cls)]
                conf = float(box.conf)
                bbox = box.xyxy[0].tolist()

                detection.append({
                    'class' : cls,
                    'confidence' : conf,
                    'bbox' : bbox,
                    'count' : 1
                })

                class_counts[cls] = class_counts.get(cls, 0) + 1

        for det in detection:
            det['count'] = class_counts[det['class']]

        return {
            'image_path' : str(image_path),
            'detections' : detection,
            'total_objects' : len(detection),
            'unique_class' : list(class_counts.keys()), # [0, 1, 2]
            'class_counts' : class_counts # {0 : 3, 1 : 10, 2, : 1}
        }


    def process_directory(self, directory):
        metadata = []

        patterns = [f"*{ext}" for ext in self.extensions]

        image_paths = []
        for pattern in patterns:
            image_paths.extend(Path(directory).glob(pattern))

        for img_path in image_paths:
            try:
                metadata.append(self.process_image(img_path))
            except Exception as e:
                print(f"Error processing {img_path}: {str(e)}")
                continue
        # print(metadata)
        return metadata
