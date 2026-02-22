import torch
import torch.nn as nn


class MultiScaleECGClassifier(nn.Module):
    """
    Multi-scale CNN that captures ECG features at different temporal scales.
    
    Architecture:
    - 3 parallel branches with different kernel sizes (3, 7, 15)
    - Small kernels: capture fine details (sharp QRS transitions)
    - Medium kernels: capture overall beat morphology
    - Large kernels: capture coarse shape (wide VE complexes)
    - Features concatenated and fused
    """
    
    def __init__(self, input_size=200, num_classes=5, dropout=0.3):
        super().__init__()
        
        # Branch 1: Fine-scale features (kernel=3)
        self.branch_fine = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),
            
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),
        )
        
        # Branch 2: Medium-scale features (kernel=7)
        self.branch_medium = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),
            
            nn.Conv1d(32, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),
        )
        
        # Branch 3: Coarse-scale features (kernel=15)
        self.branch_coarse = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=15, padding=7),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),
            
            nn.Conv1d(32, 64, kernel_size=15, padding=7),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),
        )
        
        # Fusion layer - combine all scales (64*3 = 192 channels)
        self.fusion = nn.Sequential(
            nn.Conv1d(192, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        # Ensure correct input shape
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (batch, seq_len) → (batch, 1, seq_len)
        
        # Extract features at different scales
        features_fine = self.branch_fine(x)      # (batch, 64, seq_len/4)
        features_medium = self.branch_medium(x)  # (batch, 64, seq_len/4)
        features_coarse = self.branch_coarse(x)  # (batch, 64, seq_len/4)
        
        # Concatenate along channel dimension
        features = torch.cat([features_fine, features_medium, features_coarse], dim=1)
        # Now: (batch, 192, seq_len/4)
        
        # Fuse and pool
        fused = self.fusion(features)  # (batch, 256, 1)
        
        # Classify
        output = self.classifier(fused)
        
        return output