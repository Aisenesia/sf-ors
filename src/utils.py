import json
import numpy as np
import base64
import networkx as nx
import cv2
import os
import glob
import yaml
import re

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

def normalize_label(label):
    """
    Normalize label for comparison.
    Handles variations like:
    - "Green Light" -> "green_light"
    - "class_0" -> "green_light" (if in mapping)
    - "Red Light" -> "red_light"
    """
    if not label:
        return ""
    
    # Convert to lowercase and replace spaces with underscores
    normalized = label.lower().strip().replace(" ", "_")
    
    return normalized

def create_label_mapping(class_names):
    """
    Create a mapping between class IDs, names, and normalized forms.
    
    Args:
        class_names: List of class names from YAML
        
    Returns:
        dict: Mapping of various label forms to canonical normalized form
    """
    mapping = {}
    
    for idx, name in enumerate(class_names):
        normalized = normalize_label(name)
        
        # Map class_ID -> normalized name
        mapping[f"class_{idx}"] = normalized
        
        # Map class ID number -> normalized name
        mapping[str(idx)] = normalized
        
        # Map original name -> normalized
        mapping[name.lower()] = normalized
        
        # Map normalized -> normalized (identity)
        mapping[normalized] = normalized
    
    return mapping

def labels_match(label1, label2, label_mapping=None):
    """
    Check if two labels match, considering various naming conventions.
    
    Args:
        label1: First label (e.g., "Green Light", "class_0")
        label2: Second label (e.g., "green_light", "Green Light")
        label_mapping: Optional mapping dict from create_label_mapping
        
    Returns:
        bool: True if labels represent the same class
    """
    norm1 = normalize_label(label1)
    norm2 = normalize_label(label2)
    
    # Direct match
    if norm1 == norm2:
        return True
    
    # If we have a mapping, resolve both and compare
    if label_mapping:
        resolved1 = label_mapping.get(norm1, norm1)
        resolved2 = label_mapping.get(norm2, norm2)
        return resolved1 == resolved2
    
    return False

def save_object(filepath, metadata, graph, keypoints, descriptors):
    """
    Saves the trained object model to a JSON file.
    """
    # Serialize Graph
    # We save nodes and edges with their attributes
    graph_data = nx.node_link_data(graph)
    
    # Serialize Keypoints
    # cv2.KeyPoint is not JSON serializable
    kp_list = []
    if keypoints:
        for kp in keypoints:
            kp_list.append({
                'pt': kp.pt,
                'size': kp.size,
                'angle': kp.angle,
                'response': kp.response,
                'octave': kp.octave,
                'class_id': kp.class_id
            })
        
    # Serialize Descriptors (Numpy array)
    if descriptors is not None:
        desc_b64 = base64.b64encode(descriptors.tobytes()).decode('utf-8')
        desc_shape = descriptors.shape
        desc_dtype = str(descriptors.dtype)
    else:
        desc_b64 = None
        desc_shape = None
        desc_dtype = None
        
    data = {
        "meta": metadata,
        "structure": graph_data,
        "features": {
            "keypoints": kp_list,
            "descriptors": {
                "data": desc_b64,
                "shape": desc_shape,
                "dtype": desc_dtype
            }
        }
    }
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=4, cls=NumpyEncoder)

def load_object(filepath):
    """
    Loads a trained object model from a JSON file.
    """
    with open(filepath, 'r') as f:
        data = json.load(f)
        
    # Reconstruct Graph
    graph = nx.node_link_graph(data["structure"])
    
    # Reconstruct Keypoints
    keypoints = []
    for kp_dict in data["features"]["keypoints"]:
        kp = cv2.KeyPoint(
            x=kp_dict['pt'][0],
            y=kp_dict['pt'][1],
            size=kp_dict['size'],
            angle=kp_dict['angle'],
            response=kp_dict['response'],
            octave=kp_dict['octave'],
            class_id=kp_dict['class_id']
        )
        keypoints.append(kp)
        
    # Reconstruct Descriptors
    desc_info = data["features"]["descriptors"]
    if desc_info["data"] is not None:
        desc_bytes = base64.b64decode(desc_info["data"])
        descriptors = np.frombuffer(desc_bytes, dtype=desc_info["dtype"])
        descriptors = descriptors.reshape(desc_info["shape"])
    else:
        descriptors = None
        
    return data["meta"], graph, keypoints, descriptors

def load_yolo_dataset(dataset_path):
    """
    Load YOLO dataset from either a YAML config file or a directory path.
    
    Args:
        dataset_path: Path to either:
                     - A YAML file (dataset.yaml) containing dataset configuration
                     - A directory containing 'images' and 'labels' subdirectories
    
    Returns:
        dataset: List of dictionaries containing:
                - 'image_path': Full path to the image
                - 'image': Loaded image (BGR)
                - 'class_id': Class ID from label file
                - 'class_name': Class name
                - 'bbox': Bounding box in YOLO format [x_center, y_center, width, height] (normalized)
                - 'bbox_pixel': Bounding box in pixel coordinates [x1, y1, x2, y2]
                - 'mask': Binary mask of the bounding box region
        class_names: List of class names
    """
    class_names = []
    images_dir = None
    labels_dir = None
    dataset_root = None
    
    # Check if it's a YAML file
    if dataset_path.endswith('.yaml') or dataset_path.endswith('.yml'):
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"YAML file not found: {dataset_path}")
        
        with open(dataset_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Get dataset root (directory containing the yaml file)
        dataset_root = os.path.dirname(os.path.abspath(dataset_path))
        
        # Parse paths from YAML (support various YOLO YAML formats)
        if 'path' in config:
            base_path = config['path']
            if not os.path.isabs(base_path):
                base_path = os.path.join(dataset_root, base_path)
        else:
            base_path = dataset_root
        
        # Try to find images and labels directories
        if 'train' in config:
            train_path = config['train']
            if not os.path.isabs(train_path):
                train_path = os.path.join(base_path, train_path)
            if 'images' in train_path:
                images_dir = train_path
                labels_dir = train_path.replace('images', 'labels')
            else:
                images_dir = os.path.join(train_path, 'images')
                labels_dir = os.path.join(train_path, 'labels')
        elif 'val' in config:
            val_path = config['val']
            if not os.path.isabs(val_path):
                val_path = os.path.join(base_path, val_path)
            if 'images' in val_path:
                images_dir = val_path
                labels_dir = val_path.replace('images', 'labels')
            else:
                images_dir = os.path.join(val_path, 'images')
                labels_dir = os.path.join(val_path, 'labels')
        else:
            # Fallback to standard structure
            images_dir = os.path.join(base_path, 'images')
            labels_dir = os.path.join(base_path, 'labels')
        
        # Get class names
        if 'names' in config:
            names = config['names']
            if isinstance(names, dict):
                # Format: {0: 'class1', 1: 'class2'}
                class_names = [names[i] for i in sorted(names.keys())]
            elif isinstance(names, list):
                # Format: ['class1', 'class2']
                class_names = names
    else:
        # Assume it's a directory path
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset directory not found: {dataset_path}")
        
        dataset_root = dataset_path
        images_dir = os.path.join(dataset_path, 'images')
        labels_dir = os.path.join(dataset_path, 'labels')
        
        # Try to load class names from classes.txt
        classes_file = os.path.join(dataset_path, 'classes.txt')
        if os.path.exists(classes_file):
            with open(classes_file, 'r') as f:
                class_names = [line.strip() for line in f.readlines()]
    
    # Validate directories
    if not os.path.exists(images_dir):
        raise ValueError(f"Images directory not found: {images_dir}")
    if not os.path.exists(labels_dir):
        raise ValueError(f"Labels directory not found: {labels_dir}")
    
    print(f"Loading YOLO dataset from: {dataset_root}")
    print(f"  Images: {images_dir}")
    print(f"  Labels: {labels_dir}")
    print(f"  Classes: {class_names if class_names else 'Not specified'}")
    
    # Get all image files
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.JPG', '*.JPEG', '*.PNG', '*.BMP']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(images_dir, ext)))
        # Also check subdirectories
        image_files.extend(glob.glob(os.path.join(images_dir, '**', ext), recursive=True))
    
    # Remove duplicates
    image_files = list(set(image_files))
    
    print(f"Found {len(image_files)} images")
    
    dataset = []
    skipped = 0
    
    for img_path in image_files:
        # Get corresponding label file
        img_name = os.path.splitext(os.path.basename(img_path))[0]
        
        # Try to find label file (handle subdirectories)
        relative_path = os.path.relpath(img_path, images_dir)
        relative_dir = os.path.dirname(relative_path)
        label_path = os.path.join(labels_dir, relative_dir, f"{img_name}.txt")
        
        if not os.path.exists(label_path):
            # Try without subdirectory
            label_path = os.path.join(labels_dir, f"{img_name}.txt")
        
        if not os.path.exists(label_path):
            skipped += 1
            continue
        
        # Load image
        image = cv2.imread(img_path)
        if image is None:
            print(f"Warning: Could not load image {img_path}")
            skipped += 1
            continue
        
        h, w = image.shape[:2]
        
        # Parse label file (YOLO format: class_id x_center y_center width height)
        with open(label_path, 'r') as f:
            for line in f.readlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                
                try:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    
                    # Convert YOLO format to pixel coordinates
                    x1 = int((x_center - width / 2) * w)
                    y1 = int((y_center - height / 2) * h)
                    x2 = int((x_center + width / 2) * w)
                    y2 = int((y_center + height / 2) * h)
                    
                    # Ensure coordinates are within image bounds
                    x1 = max(0, min(x1, w - 1))
                    y1 = max(0, min(y1, h - 1))
                    x2 = max(0, min(x2, w - 1))
                    y2 = max(0, min(y2, h - 1))
                    
                    # Skip invalid boxes
                    if x2 <= x1 or y2 <= y1:
                        continue
                    
                    # Create binary mask for the bounding box region
                    mask = np.zeros((h, w), dtype=np.uint8)
                    mask[y1:y2, x1:x2] = 255
                    
                    # Get class name
                    class_name = class_names[class_id] if class_id < len(class_names) else f"class_{class_id}"
                    
                    dataset.append({
                        'image_path': img_path,
                        'image': image.copy(),
                        'class_id': class_id,
                        'class_name': class_name,
                        'bbox': [x_center, y_center, width, height],
                        'bbox_pixel': [x1, y1, x2, y2],
                        'mask': mask
                    })
                except (ValueError, IndexError) as e:
                    print(f"Warning: Invalid label format in {label_path}: {line.strip()}")
                    continue
    
    if skipped > 0:
        print(f"Skipped {skipped} images (no labels or failed to load)")
    
    print(f"Loaded {len(dataset)} annotated objects from YOLO dataset")
    
    return dataset, class_names
