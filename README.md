# ECG Arrhythmia Classification

Deep learning classifier for automated ECG arrhythmia detection using the MIT-BIH Arrhythmia Database.

## Results

- **Test Accuracy: 95.21%** (patient-wise split)
- **Weighted F1: 94.28%**
- Patient-wise splitting ensures clinically valid evaluation

## Architecture

- **Model:** 3-layer CNN with batch normalization
- **Parameters:** ~500K
- **Input:** 200-sample ECG windows (0.56s at 360 Hz)

## Performance by Class

| Class         | F1 Score | Support |
|---------------|----------|---------|
| Normal        |    97.3% |  17,005 |
| Ventricular   |    76.1% |   1,165 |
| Paced         |    94.9% |   2,063 |

*Note: Supraventricular (304 samples) and Fusion (23 samples) excluded due to extreme rarity (<2% of data)*

## Methodology

**Patient-Wise Splitting:**
- Ensures no patient appears in multiple splits
- Evaluates true generalization to new patients
- Critical for clinical validity

**Per-Beat Normalization:**
- Preserves morphological differences between beat types
- Essential for distinguishing ventricular from normal beats

## Quick Start
```bash
# Install dependencies
pip install -r requirements.txt

# Download data
python scripts/download_data.py

# Train model
python train.py

# Model + metrics saved to outputs/train_TIMESTAMP/
# Training log saved to training_logs/train_TIMESTAMP.log
```

## Project Structure
```
├── src/
│   ├── data/           # Data loading and preprocessing
│   ├── models/         # Model architectures
│   ├── training/       # Training and evaluation logic
│   ├── utils/          # Configuration and helpers
|   └── visualization/  # Plots and report generator
├── train.py            # Main training script
├── requirements.txt          
└── README.md
```

## Technical Highlights

- **Modular design** - Clean separation of concerns
- **Configurable** - Easy to adjust hyperparameters
- **Reproducible** - Fixed random seeds
- **Well-documented** - Comprehensive code comments

## Results

### Overall Performance

<p align="center">
  <img src="outputs/train_20260221_141602/figures/1_summary.png" width="900">
</p>

**Key Highlights:**
- 95.6% overall accuracy with patient-wise splitting
- 97.5% F1 on Normal beats (most common class)
- 81.7% F1 on Ventricular beats (critical arrhythmia)
- 94.2% F1 on Paced beats

### Confusion Matrix

<p align="center">
  <img src="outputs/train_20260221_141602/figures/confusion_matrix.png" width="700">
</p>

Green diagonal shows correct predictions. Model achieves >99% specificity on Normal beats while maintaining good sensitivity for dangerous arrhythmias (VE).

### Sample ECG Morphology

<p align="center">
  <img src="outputs/train_20260221_141602/figures/sample_beats.png" width="700">
</p>

## Citation

Dataset: MIT-BIH Arrhythmia Database
- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Eng in Med and Biol 20(3):45-50 (May-June 2001).
