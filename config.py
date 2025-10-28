"""
Configuration for DIN Pipeline
"""

class Config:
    """Configuration for entire pipeline"""
    
    # Data paths
    DATA_DIR = "data"
    RAW_DATA = "posts_data.json"
    ITEM_FEATURES = "data/item_features.json"
    FEATURE_MAPPING = "data/feature_mappings.json"
    TRAINING_DATA = "data/din_training_data.json"
    
    # Data preprocessing
    PRICE_MIN = 1e5
    PRICE_MAX = 2e7
    AREA_MIN = 5.0
    AREA_MAX = 100.0
    
    # Data generation
    NUM_USERS = 5000
    MIN_HIST_LEN = 3
    MAX_HIST_LEN = 50
    NEG_POS_RATIO = 1.0  # number of negatives per positive
    HARD_NEG_RATIO = 0.3  # 30% of negatives are hard negatives
    
    # Data split
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    RANDOM_SEED = 42
    
    # Model architecture
    EMBED_DIM = 64
    ATTN_HIDDEN = [80, 40]
    MLP_HIDDEN = [128, 64]
    DROPOUT = 0.3
    
    # Training
    BATCH_SIZE = 512
    EPOCHS = 20
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-5
    LR_DECAY_FACTOR = 0.9
    LR_DECAY_STEP = 2
    MAX_GRAD_NORM = 5.0
    EARLY_STOP_PATIENCE = 5
    
    # Device
    DEVICE = "cuda" if __import__('torch').cuda.is_available() else "cpu"
    NUM_WORKERS = 4
    
    # Checkpoints
    SAVE_DIR = "checkpoints"
    BEST_MODEL = "din_best.pt"