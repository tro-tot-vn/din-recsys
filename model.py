"""
Deep Interest Network (DIN) Model
"""

import torch
import torch.nn as nn
from config import Config


class DINModel(nn.Module):
    """Deep Interest Network"""
    
    def __init__(self, n_districts, n_prices, n_areas, config: Config):
        super().__init__()
        
        # Embeddings
        self.emb_dist = nn.Embedding(n_districts, config.EMBED_DIM, padding_idx=0)
        self.emb_price = nn.Embedding(n_prices, config.EMBED_DIM, padding_idx=0)
        self.emb_area = nn.Embedding(n_areas, config.EMBED_DIM, padding_idx=0)
        
        # Attention
        attn_layers = []
        in_dim = config.EMBED_DIM * 3
        for h in config.ATTN_HIDDEN:
            attn_layers += [nn.Linear(in_dim, h), nn.PReLU(), nn.Dropout(config.DROPOUT)]
            in_dim = h
        attn_layers += [nn.Linear(in_dim, 1)]
        self.attention = nn.Sequential(*attn_layers)
        
        # MLP
        mlp_layers = []
        in_dim = config.EMBED_DIM * 2
        for h in config.MLP_HIDDEN:
            mlp_layers += [nn.Linear(in_dim, h), nn.PReLU(), nn.Dropout(config.DROPOUT)]
            in_dim = h
        mlp_layers += [nn.Linear(in_dim, 1)]
        self.mlp = nn.Sequential(*mlp_layers)
    
    def embed_item(self, dist, price, area):
        """Embed an item"""
        return self.emb_dist(dist) + self.emb_price(price) + self.emb_area(area)
    
    def forward(self, hist_dist, hist_price, hist_area, mask, cand_dist, cand_price, cand_area):
        """
        Args:
            hist_*: [B, T]
            mask: [B, T]
            cand_*: [B]
        Returns:
            logits: [B]
        """
        B, T = hist_dist.shape
        
        # Embed history & candidate
        hist_emb = self.embed_item(hist_dist, hist_price, hist_area)  # [B,T,D]
        cand_emb = self.embed_item(cand_dist, cand_price, cand_area)  # [B,D]
        
        # Attention
        cand_expand = cand_emb.unsqueeze(1).expand(-1, T, -1)  # [B,T,D]
        attn_input = torch.cat([hist_emb, cand_expand, hist_emb * cand_expand], dim=-1)  # [B,T,3D]
        attn_scores = self.attention(attn_input).squeeze(-1)  # [B,T]
        attn_scores = attn_scores.masked_fill(mask == 0, 0)
        attn_weights = torch.relu(attn_scores).unsqueeze(-1)  # [B,T,1]
        
        # Weighted sum
        user_interest = (attn_weights * hist_emb).sum(dim=1)  # [B,D]
        
        # Prediction
        mlp_input = torch.cat([user_interest, cand_emb], dim=-1)  # [B,2D]
        logits = self.mlp(mlp_input).squeeze(-1)  # [B]
        
        return logits