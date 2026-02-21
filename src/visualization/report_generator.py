import logging
from pathlib import Path
import matplotlib.pyplot as plt
from .plots import (
    plot_confusion_matrix,
    plot_training_history,
    plot_sample_beats,
    plot_class_performance,
    plot_summary
)

logger = logging.getLogger(__name__)


def generate_report(output_dir, data_dir='data/raw'):
    """
    Generate all visualization figures for a training run
    
    Args:
        output_dir: Directory containing training results
        data_dir: Directory containing MIT-BIH data (for sample beats)
    """
    output_dir = Path(output_dir)
    figures_dir = output_dir / 'figures'
    figures_dir.mkdir(exist_ok=True)
    
    logger.info("="*70)
    logger.info("GENERATING VISUALIZATION REPORT")
    logger.info("="*70)
    logger.info(f"Output: {figures_dir}")

    logger.info("1/5 Summary Figure...")
    plot_summary(
        output_dir / 'test_results.json',
        save_path=figures_dir / 'summary.png'
    )

    logger.info("2/5 Confusion Matrix...")
    plot_confusion_matrix(
        output_dir / 'test_results.json',
        save_path=figures_dir / 'confusion_matrix.png'
    )

    logger.info("3/5 Training Curves...")
    plot_training_history(
        output_dir / 'training_history.json',
        save_path=figures_dir / 'training_curves.png'
    )

    logger.info("4/5 Sample Beats...")
    plot_sample_beats(
        data_dir=data_dir,
        save_path=figures_dir / 'sample_beats.png'
    )
    
    logger.info("5/5 Class Performance...")
    plot_class_performance(
        output_dir / 'test_results.json',
        save_path=figures_dir / 'class_performance.png'
    )

    logger.info("="*70)
    logger.info("REPORT COMPLETE")
    logger.info("="*70)
    logger.info(f"Generated {len(list(figures_dir.glob('*.png')))} figures:")
    for fig_path in sorted(figures_dir.glob('*.png')):
        logger.info(f"  {fig_path.name}")
    logger.info(f"Location: {figures_dir}")