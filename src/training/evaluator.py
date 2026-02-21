import logging
import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    roc_auc_score
)
import json
from pathlib import Path

logger = logging.getLogger(__name__)


class ECGEvaluator:
    """Handles model evaluation"""
    
    def __init__(self, model, device, class_names):
        self.model = model
        self.device = device
        self.class_names = class_names
    
    def evaluate(self, test_loader):
        """Evaluate model on test set"""
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x = batch_x.to(self.device)
                outputs = self.model(batch_x)
                probs = torch.softmax(outputs, dim=1)
                preds = outputs.argmax(dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(batch_y.numpy())
                all_probs.extend(probs.cpu().numpy())
        
        return np.array(all_labels), np.array(all_preds), np.array(all_probs)
    
    def calculate_metrics(self, y_true, y_pred, y_prob):
        """Calculate all metrics"""
        metrics = {
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'macro_f1': float(f1_score(y_true, y_pred, average='macro')),
            'weighted_f1': float(f1_score(y_true, y_pred, average='weighted')),
            'per_class_f1': f1_score(y_true, y_pred, average=None).tolist(),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
        }
        
        # ROC-AUC per class
        metrics['roc_auc'] = []
        for i in range(len(self.class_names)):
            try:
                y_true_binary = (y_true == i).astype(int)
                auc = roc_auc_score(y_true_binary, y_prob[:, i])
                metrics['roc_auc'].append(float(auc))
            except:
                metrics['roc_auc'].append(None)
        
        return metrics
    
    def print_results(self, metrics):
        """Log evaluation results"""
        logger.info("="*70)
        logger.info("TEST RESULTS")
        logger.info("="*70)
        logger.info("Overall Metrics:")
        logger.info(f"  Accuracy:    {metrics['accuracy']:.4f}")
        logger.info(f"  Macro F1:    {metrics['macro_f1']:.4f}")
        logger.info(f"  Weighted F1: {metrics['weighted_f1']:.4f}")

        logger.info("Per-Class Performance:")
        logger.info(f"{'Class':<6} {'Name':<22} {'F1 Score':<10}")
        logger.info("-" * 40)
        for i, (name, score) in enumerate(zip(self.class_names, metrics['per_class_f1'])):
            logger.info(f"{i:<6} {name:<22} {score:8.4f}")

        cm = np.array(metrics['confusion_matrix'])
        logger.info("Confusion Matrix:\n%s", cm)
    
    def save_results(self, metrics, output_dir):
        """Save results to file"""
        output_dir = Path(output_dir)
        
        with open(output_dir / 'test_results.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        
        logger.info(f"Results saved to {output_dir / 'test_results.json'}")