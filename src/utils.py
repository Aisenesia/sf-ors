import json
import numpy as np
import base64
import networkx as nx
import cv2

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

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
