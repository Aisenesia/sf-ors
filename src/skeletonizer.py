import numpy as np
import cv2
import networkx as nx
from scipy import ndimage
from skimage.morphology import skeletonize

class Skeletonizer:
    def __init__(self):
        pass

    def create_mesh_graph(self, binary_mask):
        """
        Creates a graph using morphological skeleton and contour-based approach.
        More robust to rotation and scale changes.
        """
        h, w = binary_mask.shape
        G = nx.Graph()
        
        # Normalize mask
        mask_norm = (binary_mask > 0).astype(np.uint8)
        
        if mask_norm.sum() < 10:
            return G  # Empty mask
        
        # Method 1: Use contour approximation for shape structure
        contours, _ = cv2.findContours(mask_norm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return G
        
        # Get the largest contour
        main_contour = max(contours, key=cv2.contourArea)
        
        # Approximate contour to reduce points while preserving shape
        epsilon = 0.02 * cv2.arcLength(main_contour, True)
        approx = cv2.approxPolyDP(main_contour, epsilon, True)
        
        # Add contour points as nodes
        coord_to_id = {}
        for i, pt in enumerate(approx):
            x, y = int(pt[0][0]), int(pt[0][1])
            G.add_node(i, pos=(x, y), node_type='contour')
            coord_to_id[(x, y)] = i
        
        # Connect contour points in sequence (creates the outline)
        for i in range(len(approx)):
            u = i
            v = (i + 1) % len(approx)
            pos_u = G.nodes[u]['pos']
            pos_v = G.nodes[v]['pos']
            dist = float(np.sqrt((pos_u[0] - pos_v[0])**2 + (pos_u[1] - pos_v[1])**2))
            G.add_edge(u, v, weight=dist, edge_type='boundary')
        
        # Method 2: Add skeleton-based internal structure
        try:
            # Create skeleton
            skeleton = skeletonize(mask_norm)
            
            # Find junction and endpoint pixels
            kernel = np.ones((3, 3), np.uint8)
            skeleton_dilated = cv2.dilate(skeleton.astype(np.uint8), kernel, iterations=1)
            
            # Sample key points from skeleton
            skel_points = np.column_stack(np.where(skeleton > 0))
            
            if len(skel_points) > 5:
                # Sample every Nth point to avoid too dense graph
                step = max(1, len(skel_points) // 15)
                sampled = skel_points[::step]
                
                node_offset = len(G.nodes)
                for i, (y, x) in enumerate(sampled):
                    node_id = node_offset + i
                    G.add_node(node_id, pos=(int(x), int(y)), node_type='skeleton')
                
                # Connect nearby skeleton nodes
                skeleton_nodes = [n for n in G.nodes if G.nodes[n].get('node_type') == 'skeleton']
                for i, n1 in enumerate(skeleton_nodes):
                    pos1 = G.nodes[n1]['pos']
                    for n2 in skeleton_nodes[i+1:]:
                        pos2 = G.nodes[n2]['pos']
                        dist = np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
                        
                        # Connect if within reasonable distance
                        if dist < min(w, h) * 0.3:
                            G.add_edge(n1, n2, weight=float(dist), edge_type='internal')
        except:
            pass  # Skip skeleton if it fails
        
        # Normalize edge weights (important for scale invariance)
        if len(G.edges) > 0:
            max_weight = max([G.edges[e]['weight'] for e in G.edges])
            if max_weight > 0:
                for e in G.edges:
                    G.edges[e]['weight_normalized'] = G.edges[e]['weight'] / max_weight
        
        return G

    def visualize_graph(self, image, graph):
        """
        Draws the graph nodes and edges on the image.
        """
        vis = image.copy()
        
        # Draw Edges
        for u, v in graph.edges():
            if 'pos' in graph.nodes[u] and 'pos' in graph.nodes[v]:
                pt1 = graph.nodes[u]['pos']
                pt2 = graph.nodes[v]['pos']
                cv2.line(vis, pt1, pt2, (0, 255, 255), 1) # Yellow edges
            
        # Draw Nodes
        for node in graph.nodes():
            if 'pos' in graph.nodes[node]:
                pt = graph.nodes[node]['pos']
                cv2.circle(vis, pt, 3, (0, 0, 255), -1) # Red nodes
            
        return vis
