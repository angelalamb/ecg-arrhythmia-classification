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
  <img src="assets/figures/summary.png" width="900">
</p>

**Key Highlights:**
- 95.6% overall accuracy with patient-wise splitting
- 97.5% F1 on Normal beats (most common class)
- 81.7% F1 on Ventricular beats (critical arrhythmia)
- 94.2% F1 on Paced beats
 ### Confusion Matrix

<p align="center">
  <img src="assets/figures/confusion_matrix.png" width="700">
</p>

**Highlights:**
- **98.6% accuracy on Normal beats** - critical for minimizing false alarms
- **74% sensitivity on Ventricular beats** - catches 862/1,165 dangerous arrhythmias
- **85% accuracy on Paced beats** - excellent performance on second-most common class

**Primary Challenge:** 
The model misses 25% of VE beats by classifying them as Normal. This is the main focus for future improvement, as VE beats indicate potentially life-threatening arrhythmias.

**Rare Classes:**
SVE (1.4% of data) and Fusion (0.1% of data) are not reliably detected due to extreme rarity. These classes would require additional training data or specialized detection approaches.

*Green diagonal = correct predictions. Model was optimized with 2x class weight on VE to prioritize sensitivity over pure accuracy.*

### Sample ECG Morphology

<p align="center">
  <img src="assets/figures/sample_beats.png" width="700">
</p>

## Clinical Optimization

**Prioritizing Ventricular Ectopy Detection:**

We optimized the model for **clinical sensitivity over pure metrics**:

| Metric             | Standard Model | VE-Optimized Model |
|--------------------|----------------|-------------------|
| Overall Accuracy   | 95.6%          | 94.3%             |
| **VE Sensitivity** | **72%**        | **74%** ✓         |
| VE F1 Score        | 81.7%          | 80.3%             |

**Why F1 decreased but the model is better:**
- The VE-optimized model **catches 24 more dangerous VE beats** (3% increase in sensitivity)
- Trade-off: ~60 additional false positives (Normal beats flagged as VE)
- **Clinically acceptable:** False alarms can be quickly ruled out by cardiologists, but missed VE beats could indicate life-threatening arrhythmias

**Clinical Deployment Consideration:**
In a real-world setting, we prioritize **not missing dangerous arrhythmias** over minimizing false alarms. The VE-optimized model aligns with this clinical priority.
## Citation

Dataset: MIT-BIH Arrhythmia Database
- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Eng in Med and Biol 20(3):45-50 (May-June 2001).
