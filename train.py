import argparse
import cv2
import os
import datetime
from src.preprocessor import Preprocessor
from src.skeletonizer import Skeletonizer
from src.feature_engine import FeatureEngine
from src.utils import save_object

def main():
    parser = argparse.ArgumentParser(description="Train SF-ORS Model")
    parser.add_argument("image_path", help="Path to the input image")
    parser.add_argument("label", help="Label for the object (e.g., mouse)")
    parser.add_argument("--output", default="data/trained_models", help="Output directory")
    
    args = parser.parse_args()
    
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
    
    # 2. Graph Generation (Mesh)
    print("Generating Mesh Graph...")
    graph = skeletonizer.create_mesh_graph(binary_mask, max_nodes=100)
    print(f"Graph Nodes: {len(graph.nodes)}, Edges: {len(graph.edges)}")
    
    # 3. Feature Extraction
    print("Extracting Features...")
    # Use the binary mask to only extract features from the object
    keypoints, descriptors = feature_engine.extract_features(image, mask=binary_mask)
    print(f"Features found: {len(keypoints)}")
    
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

if __name__ == "__main__":
    main()
