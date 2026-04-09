"""
Utility functions for hybrid quantum-classical model
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json


def set_seed(seed=42):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    print(f"✓ Random seed set to {seed}")


def plot_training_history(history, save_path='training_history.png'):
    """
    Plot training and validation metrics.
    
    Args:
        history: Dictionary with 'train_loss', 'train_acc', 'test_loss', 'test_acc'
        save_path: Path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    ax1.plot(history['train_loss'], label='Train Loss', marker='o', markersize=4)
    ax1.plot(history['test_loss'], label='Test Loss', marker='s', markersize=4)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # Accuracy plot
    ax2.plot(history['train_acc'], label='Train Accuracy', marker='o', markersize=4)
    ax2.plot(history['test_acc'], label='Test Accuracy', marker='s', markersize=4)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    # Add best accuracy annotation
    best_acc = max(history['test_acc'])
    best_epoch = history['test_acc'].index(best_acc) + 1
    ax2.annotate(f'Best: {best_acc:.4f}\n(Epoch {best_epoch})',
                xy=(best_epoch-1, best_acc),
                xytext=(best_epoch-1-2, best_acc-0.05),
                arrowprops=dict(arrowstyle='->', color='red'),
                fontsize=10,
                color='red')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    print(f"✓ Training history plot saved to {save_path}")
    plt.close()


def plot_comparison(history_hybrid, history_classical, save_path='model_comparison.png'):
    """
    Compare training curves of hybrid and classical models.
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
    
    epochs_h = range(1, len(history_hybrid['train_loss']) + 1)
    epochs_c = range(1, len(history_classical['train_loss']) + 1)
    
    # Train loss comparison
    ax1.plot(epochs_h, history_hybrid['train_loss'], 'o-', label='Hybrid', markersize=4)
    ax1.plot(epochs_c, history_classical['train_loss'], 's-', label='Classical', markersize=4)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss Comparison')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # Test loss comparison
    ax2.plot(epochs_h, history_hybrid['test_loss'], 'o-', label='Hybrid', markersize=4)
    ax2.plot(epochs_c, history_classical['test_loss'], 's-', label='Classical', markersize=4)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.set_title('Validation Loss Comparison')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    # Train accuracy comparison
    ax3.plot(epochs_h, history_hybrid['train_acc'], 'o-', label='Hybrid', markersize=4)
    ax3.plot(epochs_c, history_classical['train_acc'], 's-', label='Classical', markersize=4)
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Accuracy')
    ax3.set_title('Training Accuracy Comparison')
    ax3.legend()
    ax3.grid(alpha=0.3)
    
    # Test accuracy comparison
    ax4.plot(epochs_h, history_hybrid['test_acc'], 'o-', label='Hybrid', markersize=4)
    ax4.plot(epochs_c, history_classical['test_acc'], 's-', label='Classical', markersize=4)
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Accuracy')
    ax4.set_title('Validation Accuracy Comparison')
    ax4.legend()
    ax4.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    print(f"✓ Model comparison plot saved to {save_path}")
    plt.close()


def load_history(history_path):
    """Load training history from JSON file."""
    with open(history_path, 'r') as f:
        history = json.load(f)
    return history


def print_model_info(model, model_name):
    """Print model architecture and parameter count."""
    print(f"\n{'='*60}")
    print(f"Model: {model_name}")
    print(f"{'='*60}")
    print(model)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"{'='*60}\n")


def get_device():
    """Get the best available device."""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"✓ CUDA available. Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print(f"✓ CUDA not available. Using CPU")
    
    return device


def count_model_parameters(model):
    """Count trainable and total parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return total, trainable


def summary_comparison(hybrid_results, classical_results):
    """
    Print summary comparison between hybrid and classical models.
    """
    print("\n" + "="*80)
    print("SUMMARY: HYBRID vs CLASSICAL")
    print("="*80)
    
    h_metrics = hybrid_results['metrics']
    c_metrics = classical_results['metrics']
    
    print(f"\n{'Metric':<20} {'Hybrid':<15} {'Classical':<15} {'Difference':<15}")
    print("-"*80)
    
    for key in ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']:
        h_val = h_metrics.get(key, 0)
        c_val = c_metrics.get(key, 0)
        diff = h_val - c_val
        
        diff_str = f"{diff:+.4f}"
        if diff > 0:
            diff_str = "↑ " + diff_str
        elif diff < 0:
            diff_str = "↓ " + diff_str
        
        print(f"{key:<20} {h_val:<15.4f} {c_val:<15.4f} {diff_str:<15}")
    
    print("="*80 + "\n")


if __name__ == "__main__":
    # Test utility functions
    print("Utility functions loaded successfully!")
    
    # Test seed setting
    set_seed(42)
    
    # Test device detection
    device = get_device()
