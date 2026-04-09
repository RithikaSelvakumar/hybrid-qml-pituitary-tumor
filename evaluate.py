"""
Evaluation script for Hybrid Quantum-Classical Model
Includes comprehensive metrics and comparison with classical baseline
"""

import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, auc
)
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from tqdm import tqdm

from dataset import get_data_loaders
from model import HybridQuantumClassifier, ClassicalCNN


class Evaluator:
    """Evaluation class for comparing models."""
    
    def __init__(self, device, output_dir='./outputs'):
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
    
    def evaluate_model(self, model, test_loader, model_name='model'):
        """
        Comprehensive model evaluation.
        
        Args:
            model: PyTorch model
            test_loader: Test data loader
            model_name: Name of model for saving results
        
        Returns:
            Dictionary with metrics and predictions
        """
        
        model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        
        print(f"\nEvaluating {model_name}...")
        
        with torch.no_grad():
            for images, labels in tqdm(test_loader, desc="Evaluating", leave=False):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = model(images)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                
                _, predicted = torch.max(outputs.data, 1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of class 1
        
        # Convert to numpy arrays
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        # Compute metrics
        metrics = self._compute_metrics(all_labels, all_preds, all_probs)
        
        results = {
            'model_name': model_name,
            'metrics': metrics,
            'predictions': all_preds.tolist(),
            'labels': all_labels.tolist(),
            'probabilities': all_probs.tolist()
        }
        
        return results
    
    def _compute_metrics(self, labels, predictions, probabilities):
        """Compute evaluation metrics."""
        metrics = {
            'accuracy': float(accuracy_score(labels, predictions)),
            'precision': float(precision_score(labels, predictions, zero_division=0)),
            'recall': float(recall_score(labels, predictions, zero_division=0)),
            'f1_score': float(f1_score(labels, predictions, zero_division=0)),
            'roc_auc': float(roc_auc_score(labels, probabilities))
        }
        
        # Confusion matrix
        cm = confusion_matrix(labels, predictions)
        metrics['confusion_matrix'] = cm.tolist()
        metrics['tn'] = int(cm[0, 0])
        metrics['fp'] = int(cm[0, 1])
        metrics['fn'] = int(cm[1, 0])
        metrics['tp'] = int(cm[1, 1])
        
        # Sensitivity and Specificity
        if (cm[1, 0] + cm[1, 1]) > 0:
            metrics['sensitivity'] = float(cm[1, 1] / (cm[1, 0] + cm[1, 1]))
        if (cm[0, 0] + cm[0, 1]) > 0:
            metrics['specificity'] = float(cm[0, 0] / (cm[0, 0] + cm[0, 1]))
        
        return metrics
    
    def plot_confusion_matrix(self, results, save_path=None):
        """Plot confusion matrix."""
        metrics = results['metrics']
        cm = np.array(metrics['confusion_matrix'])
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                    xticklabels=['No Tumor', 'Pituitary'],
                    yticklabels=['No Tumor', 'Pituitary'])
        plt.title(f"Confusion Matrix - {results['model_name']}")
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            print(f"✓ Confusion matrix saved to {save_path}")
        
        plt.close()
    
    def plot_roc_curve(self, results, save_path=None):
        """Plot ROC curve."""
        labels = np.array(results['labels'])
        probs = np.array(results['probabilities'])
        
        fpr, tpr, _ = roc_curve(labels, probs)
        roc_auc = results['metrics']['roc_auc']
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                 label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f"ROC Curve - {results['model_name']}")
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            print(f"✓ ROC curve saved to {save_path}")
        
        plt.close()
    
    def compare_models(self, results_list, save_dir=None):
        """Compare multiple models."""
        
        if save_dir:
            save_dir = Path(save_dir)
            save_dir.mkdir(exist_ok=True)
        
        # Extract metrics
        model_names = [r['model_name'] for r in results_list]
        accuracies = [r['metrics']['accuracy'] for r in results_list]
        precisions = [r['metrics']['precision'] for r in results_list]
        recalls = [r['metrics']['recall'] for r in results_list]
        f1_scores = [r['metrics']['f1_score'] for r in results_list]
        roc_aucs = [r['metrics']['roc_auc'] for r in results_list]
        
        # Print comparison table
        print("\n" + "="*80)
        print("MODEL COMPARISON")
        print("="*80)
        print(f"{'Model':<30} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'ROC-AUC':<12}")
        print("-"*80)
        
        for i, name in enumerate(model_names):
            print(f"{name:<30} {accuracies[i]:<12.4f} {precisions[i]:<12.4f} {recalls[i]:<12.4f} {f1_scores[i]:<12.4f} {roc_aucs[i]:<12.4f}")
        
        print("="*80 + "\n")
        
        # Plot comparison
        metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
        x = np.arange(len(model_names))
        width = 0.15
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.bar(x - 2*width, accuracies, width, label='Accuracy')
        ax.bar(x - width, precisions, width, label='Precision')
        ax.bar(x, recalls, width, label='Recall')
        ax.bar(x + width, f1_scores, width, label='F1-Score')
        ax.bar(x + 2*width, roc_aucs, width, label='ROC-AUC')
        
        ax.set_ylabel('Score')
        ax.set_title('Model Performance Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=15, ha='right')
        ax.legend()
        ax.set_ylim([0, 1.1])
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_dir:
            save_path = save_dir / 'model_comparison.png'
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            print(f"✓ Comparison plot saved to {save_path}")
        
        plt.close()
        
        # Save detailed comparison to JSON
        if save_dir:
            comparison_data = {
                'model_names': model_names,
                'accuracies': accuracies,
                'precisions': precisions,
                'recalls': recalls,
                'f1_scores': f1_scores,
                'roc_aucs': roc_aucs
            }
            
            with open(save_dir / 'comparison_metrics.json', 'w') as f:
                json.dump(comparison_data, f, indent=2)
            print(f"✓ Comparison metrics saved to {save_dir / 'comparison_metrics.json'}")


def evaluate_and_compare(dataset_path='brain_tumour', 
                        hybrid_model_path=None,
                        classical_model_path=None,
                        batch_size=16):
    """
    Evaluate and compare hybrid and classical models.
    """
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✓ Using device: {device}\n")
    
    # Load dataset
    print("Loading dataset...")
    _, test_loader, _ = get_data_loaders(
        dataset_path,
        batch_size=batch_size,
        image_size=64
    )
    
    evaluator = Evaluator(device)
    results_list = []
    
    # Evaluate hybrid model
    if hybrid_model_path:
        print("\nLoading hybrid model...")
        hybrid_model = HybridQuantumClassifier(n_features=8, n_quantum_layers=2)
        hybrid_model.load_state_dict(
            torch.load(hybrid_model_path, map_location=device)
        )
        hybrid_model.to(device)
        
        results_hybrid = evaluator.evaluate_model(hybrid_model, test_loader, 'Hybrid Quantum-Classical')
        results_list.append(results_hybrid)
        
        # Print metrics
        print(f"\nHybrid Model Metrics:")
        for key, value in results_hybrid['metrics'].items():
            if key != 'confusion_matrix':
                print(f"  {key}: {value:.4f}")
        
        # Save visualizations
        evaluator.plot_confusion_matrix(results_hybrid, 'confusion_matrix_hybrid.png')
        evaluator.plot_roc_curve(results_hybrid, 'roc_curve_hybrid.png')
    
    # Evaluate classical model
    if classical_model_path:
        print("\nLoading classical model...")
        classical_model = ClassicalCNN()
        classical_model.load_state_dict(
            torch.load(classical_model_path, map_location=device)
        )
        classical_model.to(device)
        
        results_classical = evaluator.evaluate_model(classical_model, test_loader, 'Classical CNN')
        results_list.append(results_classical)
        
        # Print metrics
        print(f"\nClassical Model Metrics:")
        for key, value in results_classical['metrics'].items():
            if key != 'confusion_matrix':
                print(f"  {key}: {value:.4f}")
        
        # Save visualizations
        evaluator.plot_confusion_matrix(results_classical, 'confusion_matrix_classical.png')
        evaluator.plot_roc_curve(results_classical, 'roc_curve_classical.png')
    
    # Compare models
    if len(results_list) > 1:
        evaluator.compare_models(results_list)
    
    return results_list


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate models')
    parser.add_argument('--dataset', type=str, default='brain_tumour',
                        help='Path to dataset')
    parser.add_argument('--hybrid-model', type=str, default=None,
                        help='Path to hybrid model checkpoint')
    parser.add_argument('--classical-model', type=str, default=None,
                        help='Path to classical model checkpoint')
    parser.add_argument('--batch-size', type=int, default=16,
                        help='Batch size for evaluation')
    
    args = parser.parse_args()
    
    results = evaluate_and_compare(
        dataset_path=args.dataset,
        hybrid_model_path=args.hybrid_model,
        classical_model_path=args.classical_model,
        batch_size=args.batch_size
    )
