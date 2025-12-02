import numpy as np
import cv2
import networkx as nx

class Skeletonizer:
    def __init__(self):
        pass

    def create_mesh_graph(self, binary_mask, grid_step=20):
        """
        Creates a grid-based mesh graph covering the binary mask.
        """
        h, w = binary_mask.shape
        G = nx.Graph()
        
        # 1. Create Nodes
        # We scan the mask with a stride of grid_step
        # We only add nodes where the mask is foreground (255)
        
        # Generate grid coordinates
        ys = range(grid_step // 2, h, grid_step)
        xs = range(grid_step // 2, w, grid_step)
        
        # Use a set for fast lookup
        valid_nodes = set()
        
        for y in ys:
            for x in xs:
                if binary_mask[y, x] > 0:
                    node = (int(x), int(y))
                    G.add_node(node, pos=node)
                    valid_nodes.add(node)
                    
        # 2. Create Edges
        # Connect neighbors
        for node in valid_nodes:
            x, y = node
            
            # Right neighbor
            neighbor_r = (x + grid_step, y)
            if neighbor_r in valid_nodes:
                G.add_edge(node, neighbor_r, weight=float(grid_step))
                
            # Down neighbor
            neighbor_d = (x, y + grid_step)
            if neighbor_d in valid_nodes:
                G.add_edge(node, neighbor_d, weight=float(grid_step))
                
            # Diagonal neighbors (makes it a triangular mesh)
            neighbor_dr = (x + grid_step, y + grid_step)
            if neighbor_dr in valid_nodes:
                 dist = float(np.sqrt(2) * grid_step)
                 G.add_edge(node, neighbor_dr, weight=dist)
                 
            neighbor_dl = (x - grid_step, y + grid_step)
            if neighbor_dl in valid_nodes:
                 dist = float(np.sqrt(2) * grid_step)
                 G.add_edge(node, neighbor_dl, weight=dist)

        return G

    def visualize_graph(self, image, graph):
        """
        Draws the graph nodes and edges on the image.
        """
        vis = image.copy()
        
        # Draw Edges
        for u, v in graph.edges():
            pt1 = u
            pt2 = v
            cv2.line(vis, pt1, pt2, (0, 255, 255), 1) # Yellow edges
            
        # Draw Nodes
        for node in graph.nodes():
            cv2.circle(vis, node, 2, (0, 0, 255), -1) # Red nodes
            
        return vis
