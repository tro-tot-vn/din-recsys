"""
Synthetic Data Generation Module
"""

import json
import numpy as np
from typing import List, Dict
from tqdm import tqdm
from config import Config


class DataGenerator:
    """Generate realistic synthetic user-item interactions"""
    
    def __init__(self, config: Config):
        self.config = config
        self.items = []
        self.item_map = {}
    
    def load_items(self):
        """Load processed items"""
        print(f"📁 Loading items from {self.config.ITEM_FEATURES}...")
        with open(self.config.ITEM_FEATURES, "r", encoding="utf-8") as f:
            self.items = json.load(f)
        self.item_map = {item["list_id"]: item for item in self.items}
        print(f"   Loaded {len(self.items)} items")
    
    def compute_similarity(self, item_a: Dict, item_b: Dict) -> float:
        """Compute similarity score between two items"""
        score = 0.0
        if item_a["district_id"] == item_b["district_id"]:
            score += 0.5
        if item_a["price_id"] == item_b["price_id"]:
            score += 0.3
        if item_a["area_id"] == item_b["area_id"]:
            score += 0.2
        # Add noise
        score += np.random.normal(0, 0.05)
        return np.clip(score, 0, 1)
    
    def generate_user_history(self, anchor_item: Dict) -> List[int]:
        """Generate browsing history for a user"""
        hist_len = np.random.randint(self.config.MIN_HIST_LEN, self.config.MAX_HIST_LEN)
        history = []
        
        # 70% similar items
        n_similar = int(hist_len * 0.7)
        similar = [
            item for item in self.items
            if self.compute_similarity(item, anchor_item) >= 0.6
        ]
        if similar:
            history.extend(np.random.choice(similar, min(n_similar, len(similar)), replace=False))
        
        # 20% medium similarity
        n_medium = int(hist_len * 0.2)
        medium = [
            item for item in self.items
            if 0.3 <= self.compute_similarity(item, anchor_item) < 0.6
        ]
        if medium:
            history.extend(np.random.choice(medium, min(n_medium, len(medium)), replace=False))
        
        # 10% random
        n_random = hist_len - len(history)
        if n_random > 0:
            history.extend(np.random.choice(self.items, min(n_random, len(self.items)), replace=False))
        
        np.random.shuffle(history)
        return [item["list_id"] for item in history[:hist_len]]
    
    def generate_samples(self) -> List[Dict]:
        """Generate all training samples"""
        print(f" Generating samples for {self.config.NUM_USERS} users...")
        samples = []
        
        for user_id in tqdm(range(self.config.NUM_USERS), desc="Generating"):
            # Sample anchor item (user preference)
            anchor = np.random.choice(self.items)
            
            # Generate history
            history_ids = self.generate_user_history(anchor)
            if len(history_ids) < self.config.MIN_HIST_LEN:
                continue
            
            # Positive sample
            pos_candidates = [
                item for item in self.items
                if self.compute_similarity(item, anchor) >= 0.6 and 
                   item["list_id"] not in history_ids
            ]
            if not pos_candidates:
                continue
            
            pos_item = np.random.choice(pos_candidates)
            samples.append({
                "user_id": f"user_{user_id}",
                "history_post_ids": history_ids,
                "candidate_post_id": pos_item["list_id"],
                "label": 1
            })
            
            # Negative samples
            num_negs = int(self.config.NEG_POS_RATIO)
            num_hard = int(num_negs * self.config.HARD_NEG_RATIO)
            
            # Hard negatives (similarity 0.3-0.5)
            hard_negs = [
                item for item in self.items
                if 0.3 <= self.compute_similarity(item, anchor) < 0.5 and
                   item["list_id"] not in history_ids
            ]
            for _ in range(min(num_hard, len(hard_negs))):
                neg = np.random.choice(hard_negs)
                samples.append({
                    "user_id": f"user_{user_id}",
                    "history_post_ids": history_ids,
                    "candidate_post_id": neg["list_id"],
                    "label": 0
                })
            
            # Easy negatives (similarity < 0.3)
            easy_negs = [
                item for item in self.items
                if self.compute_similarity(item, anchor) < 0.3 and
                   item["list_id"] not in history_ids
            ]
            num_easy = num_negs - num_hard
            for _ in range(min(num_easy, len(easy_negs))):
                neg = np.random.choice(easy_negs)
                samples.append({
                    "user_id": f"user_{user_id}",
                    "history_post_ids": history_ids,
                    "candidate_post_id": neg["list_id"],
                    "label": 0
                })
        
        return samples
    
    def analyze_samples(self, samples: List[Dict]):
        """Print statistics"""
        print(f"\n📊 Data Statistics:")
        print(f"   Total samples: {len(samples):,}")
        
        n_pos = sum(s["label"] for s in samples)
        print(f"   Positive: {n_pos:,} ({n_pos/len(samples)*100:.1f}%)")
        print(f"   Negative: {len(samples)-n_pos:,} ({(1-n_pos/len(samples))*100:.1f}%)")
        
        hist_lens = [len(s["history_post_ids"]) for s in samples]
        print(f"   History length: min={min(hist_lens)}, max={max(hist_lens)}, "
              f"mean={np.mean(hist_lens):.1f}, median={np.median(hist_lens):.0f}")
    
    def save_samples(self, samples: List[Dict]):
        """Save training data"""
        with open(self.config.TRAINING_DATA, "w", encoding="utf-8") as f:
            json.dump(samples, f, indent=2)
        print(f"💾 Saved {len(samples)} samples → {self.config.TRAINING_DATA}")
    
    def run(self):
        """Run generation pipeline"""
        print("\n" + "="*70)
        print("STEP 2: SYNTHETIC DATA GENERATION")
        print("="*70 + "\n")
        
        self.load_items()
        samples = self.generate_samples()
        self.analyze_samples(samples)
        self.save_samples(samples)
        
        print("\n✅ Data generation completed!\n")
        return samples