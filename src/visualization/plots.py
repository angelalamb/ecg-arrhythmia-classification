import logging
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
from pathlib import Path

logger = logging.getLogger(__name__)

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def plot_confusion_matrix(results_path, save_path=None):
    """
    Plot confusion matrix with counts and percentages
    
    Args:
        results_path: Path to test_results.json
        save_path: Optional path to save figure
        
    Returns:
        matplotlib Figure object
    """
    with open(results_path) as f:
        results = json.load(f)
    
    cm = np.array(results['confusion_matrix'])
    class_names = ['Normal', 'SVE', 'VE', 'Fusion', 'Paced']
    
    # Normalize to percentages
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm_percent, cmap='Blues', vmin=0, vmax=100)
    
    ax.set_xticks(np.arange(5))
    ax.set_yticks(np.arange(5))
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.set_yticklabels(class_names)
    
    # Add annotations
    for i in range(5):
        for j in range(5):
            text_color = "white" if cm_percent[i, j] > 50 else "black"
            text = ax.text(j, i, f'{cm[i,j]}\n({cm_percent[i,j]:.1f}%)',
                          ha="center", va="center",
                          color=text_color,
                          fontsize=10,
                          fontweight='bold')
    
    ax.set_xlabel('Predicted Class', fontsize=12)
    ax.set_ylabel('True Class', fontsize=12)
    ax.set_title('Confusion Matrix - Test Set Performance', 
                 fontsize=14, fontweight='bold', pad=20)
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Percentage (%)', rotation=270, labelpad=20)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved confusion matrix to {save_path}")
    
    return fig


def plot_training_history(history_path, save_path=None):
    """
    Plot training and validation curves
    
    Args:
        history_path: Path to training_history.json
        save_path: Optional path to save figure
        
    Returns:
        matplotlib Figure object
    """
    with open(history_path) as f:
        history = json.load(f)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss curves
    axes[0].plot(epochs, history['train_loss'], 'b-', 
                label='Training Loss', linewidth=2, marker='o', markersize=4)
    axes[0].plot(epochs, history['val_loss'], 'r-', 
                label='Validation Loss', linewidth=2, marker='s', markersize=4)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Mark best epoch
    best_epoch = np.argmin(history['val_loss']) + 1
    best_loss = min(history['val_loss'])
    axes[0].axvline(best_epoch, color='g', linestyle='--', alpha=0.7)
    axes[0].scatter([best_epoch], [best_loss], color='g', s=100, 
                   zorder=5, label=f'Best (Epoch {best_epoch})')
    axes[0].legend(fontsize=11)
    
    # Metrics curves
    axes[1].plot(epochs, history['val_acc'], 'b-', 
                label='Validation Accuracy', linewidth=2, marker='o', markersize=4)
    axes[1].plot(epochs, history['val_f1'], 'orange', 
                label='Validation Macro F1', linewidth=2, marker='s', markersize=4)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Score', fontsize=12)
    axes[1].set_title('Validation Metrics', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 1])
    
    # Add final values
    final_acc = history['val_acc'][-1]
    final_f1 = history['val_f1'][-1]
    axes[1].text(0.02, 0.98, 
                f'Final Accuracy: {final_acc:.4f}\nFinal Macro F1: {final_f1:.4f}',
                transform=axes[1].transAxes, fontsize=10,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved training curves to {save_path}")
    
    return fig


def plot_sample_beats(data_dir='data/raw', save_path=None):
    """
    Plot sample ECG beats from each class
    
    Args:
        data_dir: Path to MIT-BIH data
        save_path: Optional path to save figure
        
    Returns:
        matplotlib Figure object
    """
    from src.data.loader import MITBIHLoader
    
    loader = MITBIHLoader(data_dir)
    patient_beats, patient_labels = loader.load_all_patients(window_size=200)
    
    # Collect beats by class
    class_beats = {i: [] for i in range(5)}
    for patient_id in patient_beats:
        for beat, label in zip(patient_beats[patient_id], patient_labels[patient_id]):
            if len(class_beats[label]) < 3:
                class_beats[label].append(beat)
    
    # Plot
    fig, axes = plt.subplots(5, 3, figsize=(15, 12))
    class_names = ['Normal', 'Supraventricular', 'Ventricular', 'Fusion', 'Paced']
    
    for i, class_name in enumerate(class_names):
        for j in range(3):
            ax = axes[i, j]
            if j < len(class_beats[i]):
                ax.plot(class_beats[i][j], linewidth=1.5, color='steelblue')
                ax.set_ylim([-4, 4])
                ax.grid(True, alpha=0.3)
                
                if j == 0:
                    ax.set_ylabel(f'Class {i}: {class_name}', 
                                 fontsize=11, fontweight='bold')
                if i == 0:
                    ax.set_title(f'Sample {j+1}', fontsize=11)
                if i == 4:
                    ax.set_xlabel('Sample Index', fontsize=10)
            else:
                ax.text(0.5, 0.5, 'No samples\navailable', 
                       ha='center', va='center', 
                       transform=ax.transAxes, fontsize=12)
                ax.axis('off')
    
    plt.suptitle('Sample ECG Beats by Arrhythmia Class', 
                fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved sample beats to {save_path}")
    
    return fig


def plot_class_performance(results_path, save_path=None):
    """
    Plot per-class F1 scores as bar chart
    
    Args:
        results_path: Path to test_results.json
        save_path: Optional path to save figure
        
    Returns:
        matplotlib Figure object
    """
    with open(results_path) as f:
        results = json.load(f)
    
    class_names = ['Normal', 'SVE', 'VE', 'Fusion', 'Paced']
    f1_scores = results['per_class_f1']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = ['green' if f1 > 0.7 else 'orange' if f1 > 0.4 else 'red' 
              for f1 in f1_scores]
    bars = ax.bar(class_names, f1_scores, color=colors, alpha=0.7, 
                  edgecolor='black', linewidth=1.5)
    
    # Add value labels
    for bar, score in zip(bars, f1_scores):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{score:.3f}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax.set_ylabel('F1 Score', fontsize=12)
    ax.set_title('Per-Class F1 Performance', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1.1])
    ax.grid(True, axis='y', alpha=0.3)
    ax.axhline(y=0.7, color='g', linestyle='--', alpha=0.5, label='Good (≥0.7)')
    ax.legend(fontsize=11)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved class performance to {save_path}")
    
    return fig


def plot_class_distribution(results_path, save_path=None):
    """
    Plot class distribution in test set
    
    Args:
        results_path: Path to test_results.json
        save_path: Optional path to save figure
        
    Returns:
        matplotlib Figure object
    """
    with open(results_path) as f:
        results = json.load(f)
    
    cm = np.array(results['confusion_matrix'])
    support = cm.sum(axis=1)
    class_names = ['Normal', 'SVE', 'VE', 'Fusion', 'Paced']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars = ax.bar(class_names, support, color='steelblue', alpha=0.7, 
                  edgecolor='black', linewidth=1.5)
    
    # Add labels
    total = support.sum()
    for bar, count in zip(bars, support):
        height = bar.get_height()
        pct = 100 * count / total
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{count:,}\n({pct:.1f}%)',
                ha='center', va='bottom', fontsize=11)
    
    ax.set_ylabel('Number of Beats', fontsize=12)
    ax.set_title('Class Distribution in Test Set', fontsize=14, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved class distribution to {save_path}")
    
    return fig