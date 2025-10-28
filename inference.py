"""
DIN Model Inference Script
Predict click probability and visualize attention weights
"""

import torch
import json
import numpy as np
from typing import List, Dict
from config import Config
from model import DINModel


class DINPredictor:
    """DIN Model Predictor"""
    
    def __init__(self, config: Config):
        self.config = config
        self.model = None
        self.item_map = {}
        self.rev_district = {}
        self.rev_price = {}
        self.rev_area = {}
        self.max_len = 50
        
    def load_model(self):
        """Load trained model and mappings"""
        print("📦 Loading model and data...")
        
        # Load item features
        with open(self.config.ITEM_FEATURES, "r", encoding="utf-8") as f:
            items = json.load(f)
        self.item_map = {it["list_id"]: it for it in items}
        
        # Load vocab sizes and mappings
        with open(self.config.FEATURE_MAPPING, "r", encoding="utf-8") as f:
            mappings = json.load(f)
        vocab_sizes = mappings["vocab_sizes"]
        
        # Create reverse mappings for display
        self.rev_district = {v: k for k, v in mappings["district_map"].items()}
        self.rev_price = {v: k for k, v in mappings["price_map"].items()}
        self.rev_area = {v: k for k, v in mappings["area_map"].items()}
        
        # Initialize model
        self.model = DINModel(
            n_districts=vocab_sizes["n_districts"],
            n_prices=vocab_sizes["n_prices"],
            n_areas=vocab_sizes["n_areas"],
            config=self.config
        )
        
        # Load checkpoint
        checkpoint_path = f"{self.config.SAVE_DIR}/{self.config.BEST_MODEL}"
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()
        
        print(f"✅ Model loaded from {checkpoint_path}")
        print(f"   Items: {len(self.item_map):,}")
        print(f"   Best AUC: {checkpoint.get('auc', 'N/A'):.4f}\n")
    
    def describe_post(self, post_id: int) -> str:
        """Get human-readable description of a post"""
        info = self.item_map.get(post_id)
        if not info:
            return f"⚠️  Post {post_id} not found"
        
        return (
            f"Post {post_id:<10} | "
            f"District: {self.rev_district[info['district_id']]:<15} | "
            f"Price: {self.rev_price[info['price_id']]:<8} | "
            f"Area: {self.rev_area[info['area_id']]:<8}"
        )
    
    def pad_sequence(self, seq: List[int], max_len: int):
        """Pad sequence to max_len"""
        seq = seq[-max_len:]
        pad_len = max_len - len(seq)
        padded = seq + [0] * pad_len
        mask = [1] * len(seq) + [0] * pad_len
        return padded, mask
    
    def prepare_input(self, history_post_ids: List[int], candidate_post_id: int):
        """Prepare input tensors for model"""
        # Validate post IDs
        for pid in history_post_ids + [candidate_post_id]:
            if pid not in self.item_map:
                raise KeyError(f"❌ Post ID {pid} not found in item features!")
        
        # Filter valid history
        hist = [pid for pid in history_post_ids if pid in self.item_map]
        if len(hist) == 0:
            raise ValueError("❌ No valid posts in history!")
        
        # Extract features
        hdist = [self.item_map[p]["district_id"] for p in hist]
        hprice = [self.item_map[p]["price_id"] for p in hist]
        harea = [self.item_map[p]["area_id"] for p in hist]
        
        # Pad sequences
        hdist, mask = self.pad_sequence(hdist, self.max_len)
        hprice, _ = self.pad_sequence(hprice, self.max_len)
        harea, _ = self.pad_sequence(harea, self.max_len)
        
        # Create tensors
        hdist = torch.tensor([hdist], dtype=torch.long)
        hprice = torch.tensor([hprice], dtype=torch.long)
        harea = torch.tensor([harea], dtype=torch.long)
        mask = torch.tensor([mask], dtype=torch.float32)
        
        # Candidate features
        c = self.item_map[candidate_post_id]
        cdist = torch.tensor([c["district_id"]], dtype=torch.long)
        cprice = torch.tensor([c["price_id"]], dtype=torch.long)
        carea = torch.tensor([c["area_id"]], dtype=torch.long)
        
        return hdist, hprice, harea, mask, cdist, cprice, carea, hist
    
    def predict(self, history_post_ids: List[int], candidate_post_id: int, 
                show_attention: bool = True) -> float:
        """
        Predict click probability for a candidate post
        
        Args:
            history_post_ids: List of post IDs in user's browsing history
            candidate_post_id: Post ID to predict
            show_attention: Whether to show attention weights
            
        Returns:
            Click probability (0-1)
        """
        print("=" * 70)
        print("🔮 DIN PREDICTION")
        print("=" * 70)
        
        # Prepare input
        hdist, hprice, harea, mask, cdist, cprice, carea, hist = \
            self.prepare_input(history_post_ids, candidate_post_id)
        
        # Display input
        print("\n📜 User History:")
        for i, pid in enumerate(hist, 1):
            print(f"  {i}. {self.describe_post(pid)}")
        
        print(f"\n🎯 Candidate Post:")
        print(f"  → {self.describe_post(candidate_post_id)}")
        
        # Predict
        with torch.no_grad():
            logit = self.model(hdist, hprice, harea, mask, cdist, cprice, carea)
            prob = torch.sigmoid(logit).item()
        
        print(f"\n{'=' * 70}")
        print(f"📊 Predicted Click Probability: {prob:.4f} ({prob*100:.2f}%)")
        print(f"{'=' * 70}")
        
        # Show attention weights
        if show_attention:
            self._show_attention(hdist, hprice, harea, mask, cdist, cprice, carea, hist)
        
        return prob
    
    def _show_attention(self, hdist, hprice, harea, mask, cdist, cprice, carea, hist):
        """Visualize attention weights"""
        with torch.no_grad():
            # Get embeddings
            hist_e = self.model.embed_item(hdist, hprice, harea)
            cand_e = self.model.embed_item(cdist, cprice, carea)
            
            B, T, D = hist_e.shape
            cand_expand = cand_e.unsqueeze(1).expand(-1, T, -1)
            
            # Compute attention
            att_in = torch.cat([hist_e, cand_expand, hist_e * cand_expand], dim=-1)
            weights = self.model.attention(att_in).squeeze(-1)
            weights = weights.masked_fill(mask == 0, 0)
            weights = torch.relu(weights).squeeze(0).cpu().numpy()
        
        # Display
        print(f"\n💡 Attention Weights (Top {len(hist)} most relevant):")
        print("-" * 70)
        
        # Sort by attention weight
        sorted_indices = np.argsort(weights[:len(hist)])[::-1]
        
        for rank, idx in enumerate(sorted_indices, 1):
            weight = weights[idx]
            pid = hist[idx]
            print(f"  {rank}. [{weight:.3f}] {self.describe_post(pid)}")
        
        print("=" * 70)
    
    def predict_batch(self, history_post_ids: List[int], 
                     candidate_post_ids: List[int]) -> Dict[int, float]:
        """
        Predict for multiple candidates at once
        
        Args:
            history_post_ids: User's browsing history
            candidate_post_ids: List of candidate post IDs
            
        Returns:
            Dictionary mapping post_id -> probability
        """
        results = {}
        
        print(f"\n🔄 Batch Prediction for {len(candidate_post_ids)} candidates...")
        
        for cand_id in candidate_post_ids:
            try:
                hdist, hprice, harea, mask, cdist, cprice, carea, _ = \
                    self.prepare_input(history_post_ids, cand_id)
                
                with torch.no_grad():
                    logit = self.model(hdist, hprice, harea, mask, cdist, cprice, carea)
                    prob = torch.sigmoid(logit).item()
                
                results[cand_id] = prob
            except Exception as e:
                print(f"⚠️  Error predicting {cand_id}: {e}")
                results[cand_id] = 0.0
        
        # Sort by probability
        sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
        
        print(f"\n📊 Top Recommendations:")
        print("-" * 70)
        for rank, (pid, prob) in enumerate(sorted_results[:10], 1):
            print(f"  {rank:2d}. [{prob:.4f}] {self.describe_post(pid)}")
        
        return results


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Initialize
    config = Config()
    predictor = DINPredictor(config)
    predictor.load_model()
     
    # Example: Single prediction
    history = [128162119, 128056027, 128114172, 128160899, 128152638]
    candidate = 128153622
    
    prob = predictor.predict(history, candidate, show_attention=True)
    
    print("\n✅ Inference completed!")