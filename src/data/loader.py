import logging
import wfdb
import numpy as np
from pathlib import Path
from collections import defaultdict
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


class MITBIHLoader:
    """Load and prepare MIT-BIH Arrhythmia Database"""
    
    AAMI_CLASSES = {
        'N': 0, 'L': 0, 'R': 0, 'e': 0, 'j': 0,    # Normal
        'A': 1, 'a': 1, 'J': 1, 'S': 1,            # Supraventricular
        'V': 2, 'E': 2,                            # Ventricular
        'F': 3,                                    # Fusion
        '/': 4, 'f': 4, 'Q': 4                     # Paced/Unknown
    }
    
    CLASS_NAMES = ['Normal', 'Supraventricular', 'Ventricular', 'Fusion', 'Paced']
    
    RECORD_NUMS = (
        list(range(100, 110)) + list(range(111, 120)) + 
        list(range(121, 125)) + list(range(200, 204)) + 
        [205, 207, 208, 209, 210] + list(range(212, 216)) + 
        [217, 219, 220, 221, 222, 223, 228] + 
        list(range(230, 235))
    )
    
    def __init__(self, data_dir='data/raw'):
        self.data_dir = Path(data_dir)
    
    def load_all_patients(self, window_size=200):
        """
        Load all patients with their beats
        
        Returns:
            patient_beats: dict {patient_id: list of beats}
            patient_labels: dict {patient_id: list of labels}
        """
        patient_beats = defaultdict(list)
        patient_labels = defaultdict(list)
        
        logger.info(f"Loading {len(self.RECORD_NUMS)} MIT-BIH records...")
        
        for rec_num in self.RECORD_NUMS:
            try:
                record = wfdb.rdrecord(str(self.data_dir / str(rec_num)))
                annotation = wfdb.rdann(str(self.data_dir / str(rec_num)), 'atr')
                
                signal = record.p_signal[:, 0]  # MLII lead
                patient_id = str(rec_num)
                
                beat_count = 0
                for r_peak, symbol in zip(annotation.sample, annotation.symbol):
                    if symbol not in self.AAMI_CLASSES:
                        continue
                    
                    # Extract beat
                    half_window = window_size // 2
                    start = r_peak - half_window
                    end = r_peak + half_window
                    
                    if start < 0 or end > len(signal):
                        continue
                    
                    beat = signal[start:end]
                    
                    # Per-beat normalization
                    beat = (beat - beat.mean()) / (beat.std() + 1e-8)
                    
                    patient_beats[patient_id].append(beat)
                    patient_labels[patient_id].append(self.AAMI_CLASSES[symbol])
                    beat_count += 1
                
                logger.info(f"  Record {rec_num}: {beat_count} beats")
            except Exception as e:
                logger.warning(f"  Record {rec_num}: {e}")
        
        total_beats = sum(len(beats) for beats in patient_beats.values())
        logger.info(f"Total: {total_beats:,} beats from {len(patient_beats)} patients")
        
        return patient_beats, patient_labels
    
    def patient_wise_split(self, patient_beats, patient_labels, 
                          test_size=0.2, val_size=0.1, random_state=42):
        """
        Split patients into train/val/test sets
        
        Returns:
            X_train, y_train, X_val, y_val, X_test, y_test
        """
        # Get patient IDs
        patient_ids = list(patient_beats.keys())
        
        # First split: train+val vs test
        train_val_patients, test_patients = train_test_split(
            patient_ids,
            test_size=test_size,
            random_state=random_state
        )
        
        # Second split: train vs val
        val_size_adjusted = val_size / (1 - test_size)
        train_patients, val_patients = train_test_split(
            train_val_patients,
            test_size=val_size_adjusted,
            random_state=random_state
        )
        
        logger.info("Patient-wise split:")
        logger.info(f"  Train: {len(train_patients)} patients")
        logger.info(f"  Val:   {len(val_patients)} patients")
        logger.info(f"  Test:  {len(test_patients)} patients")
        
        # Collect beats from assigned patients
        def collect_beats(patient_list):
            X, y = [], []
            for pid in patient_list:
                X.extend(patient_beats[pid])
                y.extend(patient_labels[pid])
            return np.array(X), np.array(y)
        
        X_train, y_train = collect_beats(train_patients)
        X_val, y_val = collect_beats(val_patients)
        X_test, y_test = collect_beats(test_patients)
        
        logger.info("Beat counts:")
        logger.info(f"  Train: {len(X_train):,}")
        logger.info(f"  Val:   {len(X_val):,}")
        logger.info(f"  Test:  {len(X_test):,}")
        
        # Store patient assignments for later reference
        self.train_patients = train_patients
        self.val_patients = val_patients
        self.test_patients = test_patients
        
        return X_train, y_train, X_val, y_val, X_test, y_test