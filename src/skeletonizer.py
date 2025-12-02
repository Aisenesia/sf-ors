import numpy as np
import cv2
import networkx as nx

class Skeletonizer:
    def __init__(self):
        pass

    def create_mesh_graph(self, binary_mask, max_nodes=100):
        """
        Creates a flexible mesh graph using Delaunay Triangulation on feature points.
        """
        h, w = binary_mask.shape
        G = nx.Graph()
        
        # 1. Detect Feature Points (Corners) inside the mask
        # We use goodFeaturesToTrack to find stable points
        corners = cv2.goodFeaturesToTrack(binary_mask, maxCorners=max_nodes, qualityLevel=0.01, minDistance=10)
        
        points = []
        if corners is not None:
            for i in range(corners.shape[0]):
                x, y = corners[i, 0]
                points.append((int(x), int(y)))
                
        # If not enough points, add some grid points to ensure coverage
        if len(points) < 10:
            grid_step = 40
            ys = range(grid_step // 2, h, grid_step)
            xs = range(grid_step // 2, w, grid_step)
            for y in ys:
                for x in xs:
                    if binary_mask[y, x] > 0:
                        points.append((int(x), int(y)))
                        
        # Add nodes to graph
        # We map coordinate tuple -> node ID
        coord_to_id = {}
        for i, pt in enumerate(points):
            G.add_node(i, pos=pt)
            coord_to_id[pt] = i
            
        # 2. Delaunay Triangulation
        rect = (0, 0, w, h)
        subdiv = cv2.Subdiv2D(rect)
        
        for pt in points:
            subdiv.insert(pt)
            
        triangleList = subdiv.getTriangleList()
        
        # 3. Create Edges from Triangles
        for t in triangleList:
            pts = [(t[0], t[1]), (t[2], t[3]), (t[4], t[5])]
            
            # Check if points are valid nodes (sometimes Subdiv2D returns points outside)
            # And check if edges are within mask
            
            # Helper to find node ID
            def get_id(p):
                # Find closest node (Subdiv2D might return slightly floaty coords)
                # But since we inserted ints, it should be close.
                # Let's just look for exact match or closest
                best_dist = 100
                best_id = -1
                for pt_coord, pid in coord_to_id.items():
                    dist = abs(pt_coord[0] - p[0]) + abs(pt_coord[1] - p[1])
                    if dist < 1.0: # Tolerance
                        return pid
                return -1

            p_ids = [get_id(p) for p in pts]
            
            # Connect 0-1, 1-2, 2-0
            for i in range(3):
                u = p_ids[i]
                v = p_ids[(i+1)%3]
                
                if u != -1 and v != -1 and u != v:
                    # Check if edge is valid (midpoint in mask)
                    pos_u = G.nodes[u]['pos']
                    pos_v = G.nodes[v]['pos']
                    
                    mid_x = int((pos_u[0] + pos_v[0]) / 2)
                    mid_y = int((pos_u[1] + pos_v[1]) / 2)
                    
                    if 0 <= mid_x < w and 0 <= mid_y < h:
                        if binary_mask[mid_y, mid_x] > 0:
                            dist = float(np.sqrt((pos_u[0]-pos_v[0])**2 + (pos_u[1]-pos_v[1])**2))
                            # Filter very long edges (concavity)
                            if dist < w * 0.5: 
                                G.add_edge(u, v, weight=dist)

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
