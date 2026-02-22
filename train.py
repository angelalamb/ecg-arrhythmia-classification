import logging
from datetime import datetime
from pathlib import Path
from xml.parsers.expat import model
from torch.utils.data import DataLoader

from src.utils.config import Config
from src.data.loader import MITBIHLoader
from src.data.dataset import ECGDataset
from src.models.multiscale_cnn import MultiScaleECGClassifier
from src.models.ecg_classifier import ECGClassifier
from src.training.trainer import ECGTrainer
from src.training.evaluator import ECGEvaluator


def setup_logging(log_dir: Path, timestamp: str) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"train_{timestamp}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(),
        ]
    )
    return logging.getLogger(__name__)


def main():
    # Configuration
    config = Config()

    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = config.output_dir / f"train_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(Path("training_logs"), timestamp)

    logger.info("="*70)
    logger.info(f"ECG ARRHYTHMIA CLASSIFICATION - Model: {config.model_name}")
    logger.info("="*70)
    logger.info(f"Output: {output_dir}")

    # Load data with patient-wise splitting
    loader = MITBIHLoader(config.data_dir)
    patient_beats, patient_labels = loader.load_all_patients(config.window_size)

    X_train, y_train, X_val, y_val, X_test, y_test = loader.patient_wise_split(
        patient_beats, patient_labels,
        test_size=config.test_size,
        val_size=config.val_size,
        random_state=config.random_state
    )

    # Create datasets and dataloaders
    train_dataset = ECGDataset(X_train, y_train)
    val_dataset = ECGDataset(X_val, y_val)
    test_dataset = ECGDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)

    # Create model
    model = MultiScaleECGClassifier(
        input_size=config.window_size,
        num_classes=5,
        dropout=config.dropout
    )

    logger.info(f"Model: {sum(p.numel() for p in model.parameters()):,} parameters")

    # Train
    trainer = ECGTrainer(model, config, output_dir)
    trainer.fit(train_loader, val_loader)

    # Evaluate
    evaluator = ECGEvaluator(model, trainer.device, MITBIHLoader.CLASS_NAMES)
    y_true, y_pred, y_prob = evaluator.evaluate(test_loader)
    
    metrics = evaluator.calculate_metrics(y_true, y_pred, y_prob)
    evaluator.print_results(metrics)
    evaluator.save_results(metrics, output_dir)
    
    # Generate visualizations
    logger.info("\nGenerating visualizations...")
    from src.visualization.report_generator import generate_report
    generate_report(output_dir, config.data_dir)
    
    logger.info("="*70)
    logger.info("COMPLETE!")
    logger.info("="*70)
    logger.info(f"\n✓ Results: {output_dir}")
    logger.info(f"✓ Figures: {output_dir / 'figures'}")   


if __name__ == "__main__":
    main()
