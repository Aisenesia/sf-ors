import argparse
import cv2
import os
import datetime
import numpy as np
from src.preprocessor import Preprocessor
from src.skeletonizer import Skeletonizer
from src.feature_engine import FeatureEngine
from src.utils import save_object, load_yolo_dataset

def main():
    parser = argparse.ArgumentParser(description="Train SF-ORS Model")
    parser.add_argument("image_path", nargs='?', help="Path to the input image")
    parser.add_argument("label", nargs='?', help="Label for the object (e.g., mouse)")
    parser.add_argument("--yolo", help="Path to YOLO dataset (folder or .yaml file) for batch training")
    parser.add_argument("--output", default="data/trained_models", help="Output directory")
    
    args = parser.parse_args()
    
    # Check if we're in YOLO mode or single image mode
    if args.yolo:
        # YOLO batch training mode
        train_yolo_dataset(args)
        return
    
    # Validate single image mode arguments
    if not args.image_path or not args.label:
        parser.error("Either provide 'image_path' and 'label', or use --yolo for batch training")
        return
    
    # Initialize modules
    preprocessor = Preprocessor()
    skeletonizer = Skeletonizer()
    feature_engine = FeatureEngine()
    
    print(f"Loading image: {args.image_path}")
    try:
        image = preprocessor.load_image(args.image_path)
        # Resize for speed
        image = preprocessor.resize_keep_aspect_ratio(image, target_width=500)
    except Exception as e:
        print(f"Error: {e}")
        return

    # 1. Preprocessing & Segmentation
    print("Select the object by drawing a rectangle. Press ENTER to confirm.")
    rect = cv2.selectROI("Select Object", image)
    cv2.destroyWindow("Select Object")
    
    print("Segmenting...")
    # If user cancelled selection (rect is all 0), use default
    if rect == (0,0,0,0):
        rect = None
        
    binary_mask, segmented_img = preprocessor.segment_image(image, rect=rect)
    
    # 2. Feature Extraction
    print("Extracting Features...")
    # Use the binary mask to only extract features from the object
    keypoints, descriptors = feature_engine.extract_features(image, mask=binary_mask)
    print(f"Features found: {len(keypoints)}")

    # 3. Graph Generation (Mesh)
    print("Generating Mesh Graph...")
    # Use the extracted keypoints as the base for the graph
    graph = skeletonizer.create_mesh_graph(binary_mask)
    print(f"Graph Nodes: {len(graph.nodes)}, Edges: {len(graph.edges)}")
    
    # 4. Save
    if not os.path.exists(args.output):
        os.makedirs(args.output)
        
    filename = f"{args.label}.json"
    filepath = os.path.join(args.output, filename)
    
    metadata = {
        "label": args.label,
        "viewpoint": "unknown", 
        "date_created": datetime.datetime.now().strftime("%Y-%m-%d")
    }
    
    save_object(filepath, metadata, graph, keypoints, descriptors)
    print(f"Model saved to {filepath}")
    
    # Visualization
    vis_graph = skeletonizer.visualize_graph(image, graph)
    
    # Draw keypoints
    vis_features = cv2.drawKeypoints(image, keypoints, None, color=(0,255,0), flags=0)
    
    cv2.imshow("Segmentation", segmented_img)
    cv2.imshow("Mesh Graph", vis_graph)
    cv2.imshow("Features", vis_features)
    
    print("Press any key to close windows...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def train_yolo_dataset(args):
    """Train models from YOLO dataset using multiple instances per class."""
    print("\n=== YOLO Dataset Batch Training Mode ===")
    
    # Initialize modules
    preprocessor = Preprocessor()
    skeletonizer = Skeletonizer()
    feature_engine = FeatureEngine()
    
    # Load YOLO dataset
    try:
        dataset, class_names = load_yolo_dataset(args.yolo)
    except Exception as e:
        print(f"Error loading YOLO dataset: {e}")
        return
    
    if not dataset:
        print("No data found in YOLO dataset.")
        return
    
    # Group dataset by class
    class_datasets = {}
    for data in dataset:
        class_name = data['class_name']
        if class_name not in class_datasets:
            class_datasets[class_name] = []
        class_datasets[class_name].append(data)
    
    print(f"\nFound {len(class_datasets)} classes:")
    for class_name, items in class_datasets.items():
        print(f"  {class_name}: {len(items)} objects")
    
    # Create output directory
    if not os.path.exists(args.output):
        os.makedirs(args.output)
    
    print(f"\nTraining models (using multiple instances per class)...\n")
    
    # Train one model per class using ALL instances
    for class_name, items in class_datasets.items():
        print(f"\nTraining class: {class_name} ({len(items)} instances)")
        
        # Use ALL instances for maximum representation
        num_samples = len(items)
        samples_to_use = items
        
        all_keypoints = []
        all_descriptors = []
        all_graphs = []
        
        print(f"  Processing {num_samples} training samples...")
        
        for i, data in enumerate(samples_to_use):
            image = data['image']
            mask = data['mask']
            
            # Resize for consistency
            image = preprocessor.resize_keep_aspect_ratio(image, target_width=500)
            scale = image.shape[1] / data['image'].shape[1]
            mask_resized = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            
            # Improve mask with morphological operations
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask_resized = cv2.morphologyEx(mask_resized, cv2.MORPH_CLOSE, kernel)
            mask_resized = cv2.morphologyEx(mask_resized, cv2.MORPH_OPEN, kernel)
            
            # Extract features
            keypoints, descriptors = feature_engine.extract_features(image, mask=mask_resized)
            
            if descriptors is not None and len(keypoints) > 0:
                all_keypoints.extend(keypoints)
                all_descriptors.append(descriptors)
                
                # Generate graph
                graph = skeletonizer.create_mesh_graph(mask_resized)
                if len(graph.nodes) > 0:
                    all_graphs.append(graph)
            
            if (i + 1) % 5 == 0:
                print(f"    Processed {i+1}/{num_samples} samples")
        
        if len(all_descriptors) == 0:
            print(f"  Warning: No features found for {class_name}, skipping")
            continue
        
        # Aggregate descriptors from all instances
        aggregated_descriptors = np.vstack(all_descriptors)
        
        print(f"  Total features extracted: {len(all_keypoints)}")
        print(f"  Aggregated descriptors shape: {aggregated_descriptors.shape}")
        
        # Select best graph (one with most structure)
        if all_graphs:
            best_graph = max(all_graphs, key=lambda g: len(g.nodes) + len(g.edges))
            print(f"  Selected graph - Nodes: {len(best_graph.nodes)}, Edges: {len(best_graph.edges)}")
        else:
            print(f"  Warning: No valid graphs for {class_name}, creating empty graph")
            import networkx as nx
            best_graph = nx.Graph()
        
        # Save aggregated model
        filename = f"{class_name}.json"
        filepath = os.path.join(args.output, filename)
        
        metadata = {
            "label": class_name,
            "viewpoint": "multiple",
            "date_created": datetime.datetime.now().strftime("%Y-%m-%d"),
            "source": "YOLO dataset - aggregated",
            "training_samples": num_samples,
            "total_features": len(all_keypoints)
        }
        
        save_object(filepath, metadata, best_graph, all_keypoints, aggregated_descriptors)
        print(f"  ✓ Model saved to {filepath}")
    
    print(f"\n{'='*60}")
    print(f"Training complete! {len(class_datasets)} models saved to {args.output}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
