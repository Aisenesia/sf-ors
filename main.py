import cv2
import os
import glob
import argparse
import numpy as np
from src.preprocessor import Preprocessor
from src.skeletonizer import Skeletonizer
from src.feature_engine import FeatureEngine
from src.matcher import Matcher
from src.utils import load_object, load_yolo_dataset, create_label_mapping, labels_match

def main():
    parser = argparse.ArgumentParser(description="Run SF-ORS Inference")
    parser.add_argument("--image", help="Path to query image. If not provided, uses webcam.")
    parser.add_argument("--yolo", help="Path to YOLO dataset (folder or .yaml file) for batch evaluation")
    parser.add_argument("--models", default="data/trained_models", help="Directory of trained models")
    args = parser.parse_args()
    
    # Initialize modules
    preprocessor = Preprocessor()
    skeletonizer = Skeletonizer()
    feature_engine = FeatureEngine()
    matcher = Matcher()
    
    # Load models
    models = []
    if not os.path.exists(args.models):
        print(f"Model directory {args.models} does not exist.")
        return

    model_files = glob.glob(os.path.join(args.models, "*.json"))
    print(f"Loading {len(model_files)} models...")
    for f in model_files:
        try:
            model = load_object(f)
            models.append(model)
            print(f"Loaded: {model[0]['label']}")
        except Exception as e:
            print(f"Failed to load {f}: {e}")
            
    if not models:
        print("No models found. Please train some models first using train.py")
        # We continue anyway to show the pipeline working, but matching will fail
    
    def process_frame(frame):
        # Resize for speed
        frame = preprocessor.resize_keep_aspect_ratio(frame, target_width=500)
        
        # 1. Segment
        # Use fast segmentation (Thresholding) instead of GrabCut
        binary_mask, segmented_img = preprocessor.fast_segment_image(frame)
        
        # 2. Features
        kps, desc = feature_engine.extract_features(frame, mask=binary_mask)
        
        # 3. Graph (Mesh)
        # Use keypoints to build graph
        graph = skeletonizer.create_mesh_graph(binary_mask)
        
        # 4. Match
        best_score = 0
        best_label = "Unknown"
        
        if models:
            for model in models:
                score = matcher.compare((graph, desc), model)
                if score > best_score:
                    best_score = score
                    best_label = model[0]['label']
        
        return best_label, best_score, segmented_img, graph, frame

    if args.yolo:
        # YOLO dataset batch evaluation mode
        print("\n=== YOLO Dataset Evaluation Mode ===")
        try:
            dataset, class_names = load_yolo_dataset(args.yolo)
        except Exception as e:
            print(f"Error loading YOLO dataset: {e}")
            return
        
        if not dataset:
            print("No data found in YOLO dataset.")
            return
        
        # Create label mapping for flexible matching
        label_mapping = create_label_mapping(class_names)
        
        print(f"\nEvaluating {len(dataset)} objects...\n")
        
        # Statistics
        total = len(dataset)
        correct = 0
        results_by_class = {}
        
        for i, data in enumerate(dataset):
            # Use the mask from YOLO bbox for segmentation
            frame = data['image']
            mask = data['mask']
            
            # Resize for speed
            frame = preprocessor.resize_keep_aspect_ratio(frame, target_width=500)
            
            # Resize mask accordingly
            scale = frame.shape[1] / data['image'].shape[1]
            mask = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            
            # Extract features using the YOLO mask
            kps, desc = feature_engine.extract_features(frame, mask=mask)
            
            # Build graph
            graph = skeletonizer.create_mesh_graph(mask)
            
            # Match against models
            best_score = 0
            best_label = "Unknown"
            
            if models:
                for model in models:
                    score = matcher.compare((graph, desc), model)
                    if score > best_score:
                        best_score = score
                        best_label = model[0]['label']
            
            # Check if prediction is correct
            ground_truth = data['class_name']
            is_correct = labels_match(best_label, ground_truth, label_mapping)
            
            if is_correct:
                correct += 1
            
            # Track per-class results
            if ground_truth not in results_by_class:
                results_by_class[ground_truth] = {'total': 0, 'correct': 0}
            results_by_class[ground_truth]['total'] += 1
            if is_correct:
                results_by_class[ground_truth]['correct'] += 1
            
            # Print result
            status = "[OK]" if is_correct else "[XX]"
            print(f"[{i+1}/{total}] {status} GT: {ground_truth:15s} | Pred: {best_label:15s} | Conf: {best_score:.3f}")
        
        # Print summary
        print("\n" + "="*60)
        print("EVALUATION SUMMARY")
        print("="*60)
        accuracy = (correct / total) * 100
        print(f"Overall Accuracy: {correct}/{total} ({accuracy:.2f}%)\n")
        
        print("Per-Class Results:")
        for class_name in sorted(results_by_class.keys()):
            stats = results_by_class[class_name]
            class_acc = (stats['correct'] / stats['total']) * 100
            print(f"  {class_name:20s}: {stats['correct']:3d}/{stats['total']:3d} ({class_acc:5.2f}%)")
        print("="*60)
        
        return
    
    if args.image:
        # Single image mode
        frame = cv2.imread(args.image)
        if frame is None:
            print("Could not load image")
            return
            
        label, score, seg, graph, processed_frame = process_frame(frame)
        print(f"Result: {label} (Confidence: {score:.2f})")
        
        vis_graph = skeletonizer.visualize_graph(processed_frame, graph)
        
        cv2.imshow("Query", processed_frame)
        cv2.imshow("Segmented", seg)
        cv2.imshow("Mesh Graph", vis_graph)
        print("Press any key to close windows...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
    else:
        # Webcam mode
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Cannot open webcam")
            return
            
        print("Starting webcam... Press 'q' to quit.")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Process frame (it handles resizing internally now)
            label, score, seg, graph, processed_frame = process_frame(frame)
            
            # Display result on frame
            cv2.putText(processed_frame, f"{label}: {score:.2f}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow("SF-ORS", processed_frame)
            
            # Optional: Show internals
            # cv2.imshow("Segmented", seg)
            # cv2.imshow("Mesh", skeletonizer.visualize_graph(processed_frame, graph))
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
