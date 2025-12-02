import networkx as nx
import numpy as np
from src.feature_engine import FeatureEngine

class Matcher:
    def __init__(self):
        self.feature_engine = FeatureEngine()

    def match_graphs(self, G1, G2):
        """
        Computes a similarity score between two graphs.
        Returns a score between 0.0 (no match) and 1.0 (perfect match).
        """
        # Simple heuristic for now:
        # Compare node count and edge count
        n1, e1 = len(G1.nodes), len(G1.edges)
        n2, e2 = len(G2.nodes), len(G2.edges)
        
        if n1 == 0 and n2 == 0:
            return 1.0
        if n1 == 0 or n2 == 0:
            return 0.0
            
        # Normalized difference
        n_diff = abs(n1 - n2) / max(n1, n2)
        e_diff = abs(e1 - e2) / max(e1, e2) if max(e1, e2) > 0 else 0
        
        # Score (1.0 is perfect)
        score = 1.0 - (0.5 * n_diff + 0.5 * e_diff)
        return max(0.0, score)

    def match_features(self, desc1, desc2):
        """
        Computes feature similarity score.
        """
        if desc1 is None or desc2 is None:
            return 0.0
            
        matches = self.feature_engine.match_features(desc1, desc2)
        
        if not matches:
            return 0.0
            
        # Score based on number of good matches
        # Heuristic: If > 10 good matches, high score.
        # Or ratio of matches to total keypoints.
        
        # Let's use average distance of top matches
        # For ORB, good matches usually have distance < 50-60
        
        good_matches = [m for m in matches if m.distance < 60]
        num_good = len(good_matches)
        
        # If we have many good matches, score is high.
        # Let's say 20 good matches is a perfect score (1.0)
        score = min(1.0, num_good / 20.0)
        
        return score

    def compare(self, query_data, saved_model):
        """
        Compares a query object (graph, descriptors) with a saved model.
        
        Args:
            query_data: tuple (graph, descriptors)
            saved_model: tuple (meta, graph, keypoints, descriptors)
            
        Returns:
            final_score: float (0.0 to 1.0)
        """
        q_graph, q_desc = query_data
        s_meta, s_graph, s_kps, s_desc = saved_model
        
        # 1. Graph Score
        graph_score = self.match_graphs(q_graph, s_graph)
        
        # 2. Feature Score
        feature_score = self.match_features(q_desc, s_desc)
        
        # Weighted Average (from readme: 0.6 Shape, 0.4 Texture)
        final_score = (0.6 * graph_score) + (0.4 * feature_score)
        
        return final_score
