import torch
from torch.utils.data import Dataset


class ECGDataset(Dataset):
    """PyTorch dataset for ECG beats"""
    
    def __init__(self, beats, labels):
        """
        Args:
            beats: numpy array of shape (n_beats, window_size)
            labels: numpy array of shape (n_beats,)
        """
        self.beats = torch.FloatTensor(beats)
        self.labels = torch.LongTensor(labels)
    
    def __len__(self):
        return len(self.beats)
    
    def __getitem__(self, idx):
        return self.beats[idx], self.labels[idx]