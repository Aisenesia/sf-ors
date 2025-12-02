# **Project Title: Structural & Feature-Based Object Recognition System (SF-ORS)**

## **1. Project Overview**

**Goal:** To build a computer vision system capable of recognizing specific objects (e.g., a mouse, a stapler) by analyzing their topological structure (skeleton) and surface texture (features) without the use of Neural Networks or Deep Learning.

**Core Philosophy:** The system treats object recognition as a two-part problem:

1. **Macro-Structure:** "Does the shape look right?" (Handled by Skeleton Graphs).

2. **Micro-Detail:** "Does the texture match?" (Handled by Feature Descriptors).


## **2. System Architecture**

The workflow is divided into two distinct pipelines: **The Trainer** (Offline) and **The Inferencer** (Real-time/Runtime).


### **2.1 The Training Pipeline (Model Creation)**

_Input:_ A clear image of the target object (ideally against a plain background).

1. **Preprocessing:** Noise reduction and Contrast Limited Adaptive Histogram Equalization (CLAHE).

2. **Segmentation:** Extracting the Foreground from the Background (ROI - Region of Interest).

3. **Skeletonization:** Reducing the ROI to a 1-pixel wide medial axis.

4. **Graph Generation:** Converting pixels into a mathematical Graph (Nodes & Edges).

5. **Feature Extraction:** Detecting interest points (Keypoints & Descriptors) within the ROI.

6. **Serialization:** Saving the Graph and Features into a .json or .pkl file.


### **2.2 The Inference Pipeline (Recognition)**

_Input:_ A live video feed or a query image.

1. **Candidate Extraction:** Rapidly finding potential objects in the scene.

2. **Graph Matching:** Comparing the candidate's skeleton to the database of known skeletons.

3. **Feature Verification:** If the skeleton is a match, verify the surface details using descriptor matching.

4. **Voting/Scoring:** Calculating a final confidence score.


## **3. Technical Specifications & Algorithms**

### **3.1 Preprocessing & Segmentation**

Since we cannot use Mask-RCNN (Deep Learning), we rely on classic segmentation.

- **Algorithm:** **GrabCut** (Iterative Graph Cut).

* _User Interaction:_ The user draws a rectangle around the object to initialize the GrabCut algorithm.

- **Fallback:** **Color Thresholding** (HSV Space) if the object has a distinct color.


### **3.2 Skeletonization (The "Mesh" Replacement)**

Instead of a 3D mesh, we generate a topological skeleton.

- **Library:** scikit-image (function: morphology.skeletonize).

- **Process:**

1. Binary Mask Input (from Segmentation).

2. Apply morphological thinning until lines are 1 pixel wide.


### **3.3 Graph Conversion**

Converting the skeleton image into a queryable data structure.

- **Nodes:** Defined as pixels with:

* 1 Neighbor (Endpoint).

* 3+ Neighbors (Junction/Intersection).

- **Edges:** The path distance (in pixels) connecting two nodes.

- **Normalization:** _Crucial Step._ All edge lengths must be normalized (0.0 to 1.0) relative to the longest edge in the graph to ensure the system works regardless of whether the camera is close or far.


### **3.4 Feature Detection**

- **Algorithm:** **ORB (Oriented FAST and Rotated BRIEF)**.

* _Why:_ It is rotation invariant, scale invariant, and much faster than SIFT.

- **Data:** We store (x, y) keypoints and the 32-byte binary descriptor for each point.


### **3.5 Matching Logic (The "Brain")**

The final score is a weighted average: Final\_Score = (0.6 \* Shape\_Score) + (0.4 \* Texture\_Score)

- **Shape Matching:** Use **Graph Edit Distance (GED)** or **Spectral Matching**.

* _Logic:_ Calculate the "cost" to transform the Query Graph into the Saved Graph.

- **Texture Matching:** **Hamming Distance** (for ORB).

* _Geometric Verification:_ Use **RANSAC** to check if the matched points align with a valid perspective transformation.


## **4. Data Structure (The "Save File")**

Each "Trained" object is saved as a JSON file.

**Filename:** logitech\_mouse\_top\_view\.json

{\
  "meta": {\
    "label": "logitech\_mouse",\
    "viewpoint": "top",\
    "date\_created": "2023-10-27"\
  },\
  "structure": {\
    "node\_count": 4,\
    "edge\_count": 3,\
    "topology\_signature": \[ \[0,1,0.5], \[1,2,1.0], \[1,3,0.2] ]\
    // Format: \[NodeA\_ID, NodeB\_ID, Normalized\_Weight]\
  },\
  "features": {\
    "keypoints": \[\[120, 45], \[130, 48], ...],\
    "descriptors": "base64\_encoded\_numpy\_array\_string"\
  }\
}


## **5. Implementation Roadmap**

1. **Milestone 1: The Vision Tool**

- Build a script that takes an image, runs GrabCut, and displays the binary mask.

2. **Milestone 2: The Skeletonizer**

- Take the mask, run skeletonize, and visualize the stick figure on top of the original image.

3. **Milestone 3: The Graph Parser**

- Write the logic to parse the skeleton pixels into a NetworkX graph object.

4. **Milestone 4: The Storage System**

- Implement save\_object() and load\_object() functions.

5. **Milestone 5: The Matcher**

- Implement the comparison logic. Start with simple images, then move to video.


## **6. Known Limitations (Risk Analysis)**

- **Occlusion:** If the skeleton is broken (e.g., your hand covers half the mouse), the Graph Topology changes drastically, causing the match to fail.

- **Viewpoint:** A skeleton generated from the side looks different than from the top. You must train multiple views per object.

- **Lighting:** GrabCut requires decent contrast. Dark objects on dark tables will fail segmentation.
