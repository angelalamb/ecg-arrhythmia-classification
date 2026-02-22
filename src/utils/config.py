from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    """Training configuration"""
    
    # Paths
    data_dir: str = 'data/raw'
    output_dir: str = 'outputs'
    
    # Data preprocessing
    window_size: int = 200
    
    # Model architecture
    dropout: float = 0.3

    # Model name
    model_name: str = 'multiscale_cnn'
    
    # Training hyperparameters
    batch_size: int = 256
    learning_rate: float = 1e-3
    epochs: int = 50
    patience: int = 10
    
    # Data splitting
    test_size: float = 0.2
    val_size: float = 0.1
    random_state: int = 500
    
    # Hardware
    device: str = 'auto'
    num_workers: int = 0
    
    def __post_init__(self):
        """Ensure paths are Path objects"""
        self.data_dir = Path(self.data_dir)
        self.output_dir = Path(self.output_dir)