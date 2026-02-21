# src/data/preprocessor.py
import numpy as np
from scipy import signal as scipy_signal

class ECGPreprocessor:
    """Preprocess ECG signals"""
    
    def __init__(self, target_fs=360, beat_window=187):
        self.target_fs = target_fs
        self.beat_window = beat_window
        
    def denoise(self, signal, fs):
        """Apply bandpass filter to remove noise"""
        nyquist = fs / 2
        low = 0.5 / nyquist
        high = 40 / nyquist
        
        b, a = scipy_signal.butter(4, [low, high], btype='band')
        return scipy_signal.filtfilt(b, a, signal)
    
    def normalize(self, signal):
        """Z-score normalization"""
        return (signal - np.mean(signal)) / (np.std(signal) + 1e-8)
    
    def segment_beats(self, signal, r_peaks, window_size=None):
        """Extract individual beats centered on R-peaks"""
        if window_size is None:
            window_size = self.beat_window
        
        half_window = window_size // 2
        beats = []
        valid_indices = []
    
        for i, r_peak in enumerate(r_peaks):
            start = r_peak - half_window
            end = r_peak + half_window + 1
        
            if start < 0 or end > len(signal):
                continue
            
            beat = signal[start:end]
        
            if len(beat) == window_size:
                # NORMALIZE EACH BEAT INDIVIDUALLY
                beat = (beat - beat.mean()) / (beat.std() + 1e-8)
                beats.append(beat)
                valid_indices.append(i)
            
        return np.array(beats), valid_indices

    def preprocess_record(self, record_data):
        """Full preprocessing pipeline for one record"""
        from .loader import MITBIHLoader
    
        signal = record_data['signal']
        fs = record_data['fs']
    
        # 1. Denoise
        signal = self.denoise(signal, fs)
    
        # 2. DO NOT normalize the whole signal here
        # (normalization now happens per-beat in segment_beats)
    
        # 3. Segment into beats (which will normalize each individually)
        beats, valid_indices = self.segment_beats(
            signal, 
            record_data['sample_indices']
        )
    
        # 4. Map all labels to AAMI classes
        loader = MITBIHLoader()
        all_labels = [loader.map_to_aami(sym) 
                    for sym in record_data['symbols']]
    
        # 5. Keep only labels for successfully segmented beats
        valid_labels = [all_labels[i] for i in valid_indices]
    
        return beats, valid_labels
    
    def preprocess_record(self, record_data):
        """Full preprocessing pipeline for one record"""
        from .loader import MITBIHLoader
        
        signal = record_data['signal']
        fs = record_data['fs']
        
        # 1. Denoise
        signal = self.denoise(signal, fs)
        
        # 2. Normalize
        signal = self.normalize(signal)
        
        # 3. Segment into beats
        beats, valid_indices = self.segment_beats(
            signal, 
            record_data['sample_indices']
        )
        
        # 4. Map all labels to AAMI classes
        loader = MITBIHLoader()
        all_labels = [loader.map_to_aami(sym) 
                     for sym in record_data['symbols']]
        
        # 5. Keep only labels for successfully segmented beats
        valid_labels = [all_labels[i] for i in valid_indices]
        
        return beats, valid_labels