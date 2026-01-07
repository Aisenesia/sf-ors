import networkx as nx
import numpy as np
import cv2
from src.feature_engine import FeatureEngine

class Matcher:
    def __init__(self):
        self.feature_engine = FeatureEngine()
    
    def create_feature_bitmask(self, graph, descriptors, bins=8):
        """
        Create a compact bitmask representation for fast pre-filtering.
        
        Args:
            graph: NetworkX graph
            descriptors: Feature descriptors (ORB)
            bins: Number of bins for histogram-based features
            
        Returns:
            np.ndarray: Binary feature vector (bitmask) for fast comparison
        """
        bitmask = []
        
        # Graph-based features (quantized)
        if len(graph.nodes) > 0:
            # Node count range (quantized into bins)
            node_count = len(graph.nodes)
            node_bins = [0, 50, 100, 200, 500, 1000, 2000, float('inf')]
            node_bin = np.digitize(node_count, node_bins)
            bitmask.extend([1 if i == node_bin else 0 for i in range(len(node_bins))])
            
            # Edge density (quantized)
            density = nx.density(graph) if len(graph.nodes) > 1 else 0.0
            density_bins = [0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
            density_bin = np.digitize(density, density_bins)
            bitmask.extend([1 if i == density_bin else 0 for i in range(len(density_bins))])
            
            # Average degree (quantized)
            degrees = [graph.degree(n) for n in graph.nodes]
            avg_degree = np.mean(degrees) if degrees else 0
            degree_bins = [0, 2, 4, 6, 8, 10, 15, 20]
            degree_bin = np.digitize(avg_degree, degree_bins)
            bitmask.extend([1 if i == degree_bin else 0 for i in range(len(degree_bins))])
        else:
            # Empty graph
            bitmask.extend([0] * (8 + 7 + 8))
        
        # Descriptor-based features
        if descriptors is not None and len(descriptors) > 0:
            # Descriptor count (quantized)
            desc_count = len(descriptors)
            desc_bins = [0, 50, 100, 200, 500, 1000, 2000, float('inf')]
            desc_bin = np.digitize(desc_count, desc_bins)
            bitmask.extend([1 if i == desc_bin else 0 for i in range(len(desc_bins))])
            
            # Mean descriptor statistics (create binary signature)
            mean_desc = np.mean(descriptors, axis=0)
            # Use median as threshold for binarization (adaptive)
            median_val = np.median(mean_desc)
            binary_sig = (mean_desc > median_val).astype(int)
            # Sample 32 bits from the signature
            sample_indices = np.linspace(0, len(binary_sig)-1, 32, dtype=int)
            bitmask.extend(binary_sig[sample_indices].tolist())
        else:
            bitmask.extend([0] * (8 + 32))
        
        return np.array(bitmask, dtype=np.uint8)
    
    def bitmask_similarity(self, mask1, mask2):
        """
        Fast Hamming distance-based similarity for bitmasks.
        
        Args:
            mask1, mask2: Binary feature vectors
            
        Returns:
            float: Similarity score (0.0 to 1.0)
        """
        if len(mask1) != len(mask2):
            return 0.0
        
        # Hamming distance: count matching bits
        matches = np.sum(mask1 == mask2)
        similarity = matches / len(mask1)
        
        return similarity

    def compute_graph_features(self, G):
        """
        Extract rotation and scale invariant graph features.
        """
        if len(G.nodes) == 0:
            return None
        
        features = {}
        
        # Basic counts (normalized)
        features['num_nodes'] = len(G.nodes)
        features['num_edges'] = len(G.edges)
        
        # Degree distribution (shape signature)
        degrees = [G.degree(n) for n in G.nodes]
        if degrees:
            features['avg_degree'] = np.mean(degrees)
            features['max_degree'] = np.max(degrees)
            features['degree_std'] = np.std(degrees)
            
            # Degree histogram (normalized)
            hist, _ = np.histogram(degrees, bins=5, range=(0, max(degrees)+1))
            features['degree_hist'] = hist / (len(degrees) + 1e-6)
        
        # Edge weight statistics (normalized)
        if len(G.edges) > 0:
            weights = [G.edges[e].get('weight_normalized', 1.0) for e in G.edges]
            features['avg_edge_weight'] = np.mean(weights)
            features['edge_weight_std'] = np.std(weights)
        
        # Graph density
        if len(G.nodes) > 1:
            features['density'] = nx.density(G)
        else:
            features['density'] = 0.0
        
        # Clustering coefficient (measure of local connectivity)
        try:
            features['clustering'] = nx.average_clustering(G)
        except:
            features['clustering'] = 0.0
        
        return features

    def match_graphs(self, G1, G2):
        """
        Improved graph matching using structural features.
        """
        f1 = self.compute_graph_features(G1)
        f2 = self.compute_graph_features(G2)
        
        if f1 is None or f2 is None:
            return 0.0
        
        scores = []
        
        # Compare node/edge counts with tolerance
        if max(f1['num_nodes'], f2['num_nodes']) > 0:
            node_sim = 1.0 - min(1.0, abs(f1['num_nodes'] - f2['num_nodes']) / max(f1['num_nodes'], f2['num_nodes']))
            scores.append(node_sim)
        
        if max(f1['num_edges'], f2['num_edges']) > 0:
            edge_sim = 1.0 - min(1.0, abs(f1['num_edges'] - f2['num_edges']) / max(f1['num_edges'], f2['num_edges']))
            scores.append(edge_sim)
        
        # Compare degree distribution (important for shape)
        if 'degree_hist' in f1 and 'degree_hist' in f2:
            # Use histogram intersection
            hist_sim = np.minimum(f1['degree_hist'], f2['degree_hist']).sum()
            scores.append(hist_sim)
        
        # Compare average degree
        if f1.get('avg_degree', 0) > 0 or f2.get('avg_degree', 0) > 0:
            max_deg = max(f1.get('avg_degree', 0), f2.get('avg_degree', 0))
            if max_deg > 0:
                deg_sim = 1.0 - min(1.0, abs(f1.get('avg_degree', 0) - f2.get('avg_degree', 0)) / max_deg)
                scores.append(deg_sim)
        
        # Compare density
        density_sim = 1.0 - abs(f1['density'] - f2['density'])
        scores.append(max(0.0, density_sim))
        
        # Compare clustering
        clustering_sim = 1.0 - abs(f1['clustering'] - f2['clustering'])
        scores.append(max(0.0, clustering_sim))
        
        if not scores:
            return 0.0
        
        # Weighted average of all similarity scores
        return np.mean(scores)

    def match_features(self, desc1, desc2):
        """
        Improved feature matching with ratio test and better scoring.
        """
        if desc1 is None or desc2 is None:
            return 0.0
        
        if len(desc1) < 2 or len(desc2) < 2:
            return 0.0
        
        # Use BFMatcher with k=2 for ratio test
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        
        try:
            matches = bf.knnMatch(desc1, desc2, k=2)
        except:
            return 0.0
        
        # Apply Lowe's ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                # Ratio test: best match should be significantly better than second best
                # Slightly more permissive for better recall
                if m.distance < 0.8 * n.distance:
                    good_matches.append(m)
        
        if len(good_matches) == 0:
            return 0.0
        
        # Score based on:
        # 1. Number of good matches
        # 2. Average quality of matches
        # 3. Ratio to total features
        
        num_good = len(good_matches)
        avg_distance = np.mean([m.distance for m in good_matches])
        
        # Normalize distance (ORB descriptors have max distance of 256)
        # More generous quality scoring
        quality_score = 1.0 - min(1.0, avg_distance / 120.0)
        
        # Normalize by number of matches (more matches = better)
        # Lower expectation for good match count
        quantity_score = min(1.0, num_good / 10.0)
        
        # Coverage score (what percentage of features matched)
        coverage = num_good / min(len(desc1), len(desc2))
        coverage_score = min(1.0, coverage * 2.5)  # More aggressive boost
        
        # Weighted combination - emphasize quantity and quality more
        final_score = 0.35 * quality_score + 0.45 * quantity_score + 0.2 * coverage_score
        
        return final_score

    def compare(self, query_data, saved_model, use_bitmask_prefilter=True):
        """
        Compares a query object (graph, descriptors) with a saved model.
        
        Args:
            query_data: tuple (graph, descriptors)
            saved_model: tuple (meta, graph, keypoints, descriptors)
            use_bitmask_prefilter: If True, use fast bitmask check first
            
        Returns:
            final_score: float (0.0 to 1.0)
        """
        q_graph, q_desc = query_data
        s_meta, s_graph, s_kps, s_desc = saved_model
        
        # Fast pre-filter using bitmask (optional but recommended)
        if use_bitmask_prefilter:
            q_mask = self.create_feature_bitmask(q_graph, q_desc)
            s_mask = self.create_feature_bitmask(s_graph, s_desc)
            mask_sim = self.bitmask_similarity(q_mask, s_mask)
            
            # If bitmask similarity is too low, skip expensive matching
            # This filters out obviously different objects
            # Lower threshold to be more permissive
            if mask_sim < 0.3:  # Threshold can be tuned
                return 0.0
        
        # 1. Graph Score (Structure)
        graph_score = self.match_graphs(q_graph, s_graph)
        
        # 2. Feature Score (Texture/Details)
        feature_score = self.match_features(q_desc, s_desc)
        
        # Adjust weights: Features are often more reliable than simplified graph
        # More permissive thresholds
        if graph_score < 0.15 or feature_score < 0.15:
            # Likely not a match
            final_score = min(graph_score, feature_score) * 0.5
        else:
            # Both have reasonable scores, combine them
            # Give more weight to features for better discrimination
            # Also add a small boost if both scores are decent
            base_score = (0.35 * graph_score) + (0.65 * feature_score)
            
            # Boost if both scores are reasonable (indicating good match)
            if graph_score > 0.3 and feature_score > 0.3:
                boost = min(0.15, (graph_score * feature_score) * 0.3)
                final_score = min(1.0, base_score + boost)
            else:
                final_score = base_score
        
        return final_score
