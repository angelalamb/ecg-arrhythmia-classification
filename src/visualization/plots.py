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
    class_names = ['Normal\n(N)', 'SVE\n(S)', 'VE\n(V)', 'Fusion\n(F)', 'Paced\n(Q)']
    
    # Normalize to percentages
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    fig, ax = plt.subplots(figsize=(11, 9))
    
    # Use diverging colormap - diagonal green (good), off-diagonal red (bad)
    im = ax.imshow(cm_percent, cmap='RdYlGn', vmin=0, vmax=100)
    
    ax.set_xticks(np.arange(5))
    ax.set_yticks(np.arange(5))
    ax.set_xticklabels(class_names, rotation=0, ha='center', fontsize=12)
    ax.set_yticklabels(class_names, fontsize=12)
    
    # Annotations - bigger font for diagonal
    for i in range(5):
        for j in range(5):
            count = cm[i, j]
            pct = cm_percent[i, j]
            
            # Determine text color based on background
            if pct > 60:
                text_color = "white"
            elif pct < 20:
                text_color = "black"
            else:
                text_color = "black"
            
            # Bigger, bold font for diagonal (correct predictions)
            if i == j:
                fontweight = 'bold'
                fontsize = 13
                text = f'{count}\n({pct:.1f}%)'
            else:
                fontweight = 'normal'
                fontsize = 11
                # Only show percentage if > 1%
                if pct > 1.0:
                    text = f'{count}\n({pct:.1f}%)'
                else:
                    text = f'{count}'
            
            ax.text(j, i, text,
                   ha="center", va="center",
                   color=text_color,
                   fontsize=fontsize,
                   fontweight=fontweight)
    
    ax.set_xlabel('Predicted Class', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Class', fontsize=14, fontweight='bold')
    ax.set_title('Confusion Matrix - Test Set Performance\n(Patient-Wise Split)', 
                fontsize=16, fontweight='bold', pad=20)
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Percentage (%)', rotation=270, labelpad=25, fontsize=12)
    
    # Add caption
    fig.text(0.5, 0.02, 
            'Diagonal values (green) represent correct predictions',
            ha='center', fontsize=11, style='italic', color='darkgreen')
    
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"✓ Saved confusion matrix to {save_path}")
    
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
                label='Training Loss', linewidth=2.5, marker='o', markersize=5)
    axes[0].plot(epochs, history['val_loss'], 'r-', 
                label='Validation Loss', linewidth=2.5, marker='s', markersize=5)
    
    # Limit y-axis to make spikes less dramatic
    max_loss = max(max(history['train_loss']), max(history['val_loss']))
    if max_loss > 1.0:
        axes[0].set_ylim([0, min(1.0, max_loss * 0.8)])
    
    axes[0].set_xlabel('Epoch', fontsize=13, fontweight='bold')
    axes[0].set_ylabel('Loss', fontsize=13, fontweight='bold')
    axes[0].set_title('Training and Validation Loss', fontsize=15, fontweight='bold', pad=15)
    axes[0].grid(True, alpha=0.3, linestyle='--')
    
    # Mark best epoch
    best_epoch = np.argmin(history['val_loss']) + 1
    best_loss = min(history['val_loss'])
    axes[0].axvline(best_epoch, color='green', linestyle='--', 
                   alpha=0.6, linewidth=2)
    axes[0].scatter([best_epoch], [best_loss], color='green', s=100, 
                   zorder=5, edgecolor='darkgreen', linewidth=2)
    
    axes[0].legend(fontsize=12, loc='upper right', framealpha=0.9)
    
    # Metrics curves
    axes[1].plot(epochs, history['val_acc'], 'b-', 
                label='Accuracy', linewidth=2.5, marker='o', markersize=5)
    axes[1].plot(epochs, history['val_f1'], 'darkorange', 
                label='Macro F1', linewidth=2.5, marker='s', markersize=5)
    
    axes[1].set_xlabel('Epoch', fontsize=13, fontweight='bold')
    axes[1].set_ylabel('Score', fontsize=13, fontweight='bold')
    axes[1].set_title('Validation Metrics', fontsize=15, fontweight='bold', pad=15)
    axes[1].grid(True, alpha=0.3, linestyle='--')
    axes[1].set_ylim([0, 1.05])
    
    # Add summary text box
    final_acc = history['val_acc'][-1]
    final_f1 = history['val_f1'][-1]
    best_acc = max(history['val_acc'])
    
    textstr = f'Best Acc: {best_acc:.3f}\nFinal Acc: {final_acc:.3f}\nFinal F1: {final_f1:.3f}'
    axes[1].text(0.98, 0.02, textstr,
                transform=axes[1].transAxes, 
                fontsize=11,
                verticalalignment='bottom',
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8, 
                         edgecolor='black', linewidth=1.5))
    
    axes[1].legend(fontsize=12, loc='lower right', framealpha=0.9)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"✓ Saved training curves to {save_path}")
    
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
                
                # Add vertical line at R-peak center
                ax.axvline(x=100, color='red', linestyle='--', alpha=0.3, linewidth=1)
                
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
        logger.info(f"✓ Saved sample beats to {save_path}")
    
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
    
    fig, ax = plt.subplots(figsize=(11, 7))
    
    colors = ['darkgreen' if f1 > 0.7 else 'orange' if f1 > 0.4 else 'darkred' 
              for f1 in f1_scores]
    bars = ax.bar(class_names, f1_scores, color=colors, alpha=0.8, 
                  edgecolor='black', linewidth=2)
    
    # Add value labels
    for bar, score in zip(bars, f1_scores):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{score:.3f}',
                ha='center', va='bottom', fontsize=14, fontweight='bold')
    
    ax.set_ylabel('F1 Score', fontsize=14, fontweight='bold')
    ax.set_xlabel('Arrhythmia Class', fontsize=14, fontweight='bold')
    ax.set_title('Per-Class F1 Performance', fontsize=16, fontweight='bold', pad=15)
    ax.set_ylim([0, 1.05])
    ax.grid(True, axis='y', alpha=0.3, linestyle='--')
    
    # Add interpretation lines
    ax.axhline(y=0.9, color='darkgreen', linestyle='--', alpha=0.5, 
              linewidth=1.5, label='Excellent (≥0.90)')
    ax.axhline(y=0.7, color='green', linestyle='--', alpha=0.5, 
              linewidth=1.5, label='Good (≥0.70)')
    ax.axhline(y=0.5, color='orange', linestyle='--', alpha=0.5, 
              linewidth=1.5, label='Fair (≥0.50)')
    
    ax.legend(fontsize=11, loc='upper right', framealpha=0.9)
    
    # Add caption
    fig.text(0.5, 0.02, 
            'SVE and Fusion have low F1 due to extreme rarity (<2% of dataset)',
            ha='center', fontsize=11, style='italic', color='gray')
    
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"✓ Saved class performance to {save_path}")
    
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
        logger.info(f"✓ Saved class distribution to {save_path}")
    
    return fig


def plot_summary(results_path, save_path=None):
    """
    Create a 1-page summary of all results
    
    Args:
        results_path: Path to test_results.json
        save_path: Optional path to save figure
        
    Returns:
        matplotlib Figure object
    """
    with open(results_path) as f:
        results = json.load(f)
    
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    # 1. Key Metrics (top-left)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axis('off')
    
    metrics_text = f"""
    TEST RESULTS
    {'='*40}
    
    Overall Accuracy:    {results['accuracy']:.2%}
    Weighted F1:         {results['weighted_f1']:.2%}
    Macro F1:            {results['macro_f1']:.2%}
    
    Per-Class F1 Scores:
    {'='*40}
    Normal:              {results['per_class_f1'][0]:.3f}
    Supraventricular:    {results['per_class_f1'][1]:.3f}
    Ventricular:         {results['per_class_f1'][2]:.3f}
    Fusion:              {results['per_class_f1'][3]:.3f}
    Paced:               {results['per_class_f1'][4]:.3f}
    
    
    Methodology:
    • Patient-wise splitting
    • 3-layer CNN architecture
    • ~500K parameters
    """
    
    ax1.text(0.1, 0.95, metrics_text, 
            transform=ax1.transAxes,
            fontsize=13,
            verticalalignment='top',
            family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    # 2. Confusion Matrix (top-right)
    ax2 = fig.add_subplot(gs[0, 1])
    cm = np.array(results['confusion_matrix'])
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    im = ax2.imshow(cm_percent, cmap='RdYlGn', vmin=0, vmax=100)
    ax2.set_xticks(np.arange(5))
    ax2.set_yticks(np.arange(5))
    ax2.set_xticklabels(['N', 'S', 'V', 'F', 'Q'])
    ax2.set_yticklabels(['N', 'S', 'V', 'F', 'Q'])
    ax2.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.colorbar(im, ax=ax2)
    
    # 3. F1 Scores (bottom-left)
    ax3 = fig.add_subplot(gs[1, 0])
    class_names = ['Normal', 'SVE', 'VE', 'Fusion', 'Paced']
    f1_scores = results['per_class_f1']
    colors = ['darkgreen' if f1 > 0.7 else 'orange' if f1 > 0.4 else 'darkred' 
              for f1 in f1_scores]
    ax3.bar(class_names, f1_scores, color=colors, alpha=0.8, edgecolor='black')
    ax3.set_ylim([0, 1.05])
    ax3.set_ylabel('F1 Score', fontweight='bold')
    ax3.set_title('Per-Class Performance', fontsize=14, fontweight='bold')
    ax3.grid(True, axis='y', alpha=0.3)
    ax3.axhline(y=0.7, color='green', linestyle='--', alpha=0.5)
    
    # 4. Class Distribution (bottom-right)
    ax4 = fig.add_subplot(gs[1, 1])
    support = cm.sum(axis=1)
    ax4.bar(class_names, support, color='steelblue', alpha=0.7, edgecolor='black')
    ax4.set_ylabel('Sample Count', fontweight='bold')
    ax4.set_title('Test Set Distribution', fontsize=14, fontweight='bold')
    ax4.grid(True, axis='y', alpha=0.3)
    
    # Add counts on bars
    for i, (bar, count) in enumerate(zip(ax4.patches, support)):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(count):,}',
                ha='center', va='bottom', fontsize=10)
    
    # Overall title
    fig.suptitle('ECG Arrhythmia Classification - Results Summary', 
                fontsize=18, fontweight='bold', y=0.98)
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"✓ Saved summary to {save_path}")
    
    return fig