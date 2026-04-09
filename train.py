"""
Training script for Hybrid Quantum-Classical Model
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
from datetime import datetime
import os

from dataset import get_data_loaders
from model import HybridQuantumClassifier, ClassicalCNN


class Trainer:
    """Trainer class for hybrid quantum-classical model."""
    
    def __init__(self, model, device, output_dir='./outputs'):
        """
        Args:
            model: PyTorch model to train
            device: torch.device (cpu or cuda)
            output_dir: Directory to save outputs
        """
        self.model = model.to(device)
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Timestamp for this run
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = self.output_dir / self.timestamp
        self.run_dir.mkdir(exist_ok=True)
        
        self.best_acc = 0
        self.best_model_path = None
        
        print(f"✓ Output directory: {self.run_dir}")
    
    def train(self, train_loader, test_loader, num_epochs=20, lr=0.001, 
              model_name='hybrid'):
        """
        Training loop.
        
        Args:
            train_loader: Training data loader
            test_loader: Test data loader
            num_epochs: Number of training epochs
            lr: Learning rate
            model_name: Name for model checkpoint (hybrid or classical)
        """
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
        
        # Training history
        history = {
            'train_loss': [],
            'train_acc': [],
            'test_loss': [],
            'test_acc': [],
            'best_accuracy': 0,
            'best_epoch': 0
        }
        
        print(f"\n{'='*70}")
        print(f"Training {model_name} model for {num_epochs} epochs")
        print(f"Device: {self.device}")
        print(f"{'='*70}\n")
        
        for epoch in range(num_epochs):
            # Training phase
            train_loss, train_acc = self._train_epoch(
                self.model, train_loader, criterion, optimizer
            )
            
            # Validation phase
            test_loss, test_acc = self._validate_epoch(
                self.model, test_loader, criterion
            )
            
            # Learning rate scheduling
            scheduler.step()
            
            # Store history
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['test_loss'].append(test_loss)
            history['test_acc'].append(test_acc)
            
            # Print progress
            print(f"Epoch [{epoch+1}/{num_epochs}]")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"  Test Loss:  {test_loss:.4f} | Test Acc:  {test_acc:.4f}")
            print()
            
            # Save best model
            if test_acc > self.best_acc:
                self.best_acc = test_acc
                history['best_accuracy'] = self.best_acc
                history['best_epoch'] = epoch + 1
                self.best_model_path = self._save_checkpoint(
                    epoch, model_name, test_acc
                )
                print(f"  ✓ Best model saved! Accuracy: {test_acc:.4f}\n")
        
        # Save training history
        history_path = self.run_dir / f'{model_name}_history.json'
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2)
        
        print(f"\n{'='*70}")
        print(f"Training Complete!")
        print(f"Best Accuracy: {self.best_acc:.4f} at epoch {history['best_epoch']}")
        print(f"History saved to: {history_path}")
        print(f"Best model saved to: {self.best_model_path}")
        print(f"{'='*70}\n")
        
        return history
    
    def _train_epoch(self, model, train_loader, criterion, optimizer):
        """Train for one epoch."""
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        progress_bar = tqdm(train_loader, desc="Training", leave=False)
        
        for images, labels in progress_bar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            progress_bar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / len(train_loader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def _validate_epoch(self, model, test_loader, criterion):
        """Validate model on test set."""
        model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            progress_bar = tqdm(test_loader, desc="Validating", leave=False)
            
            for images, labels in progress_bar:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        avg_loss = total_loss / len(test_loader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def _save_checkpoint(self, epoch, model_name, accuracy):
        """Save model checkpoint."""
        checkpoint_path = self.run_dir / f'{model_name}_epoch{epoch+1}_acc{accuracy:.4f}.pth'
        torch.save(self.model.state_dict(), checkpoint_path)
        return checkpoint_path
    
    def load_best_model(self):
        """Load the best model saved during training."""
        if self.best_model_path is None:
            print("No best model found!")
            return
        
        self.model.load_state_dict(torch.load(self.best_model_path, map_location=self.device))
        print(f"✓ Best model loaded from: {self.best_model_path}")


def train_hybrid_model(dataset_path='brain_tumour', batch_size=16, num_epochs=20, lr=0.001):
    """
    Train hybrid quantum-classical model.
    """
    
    # Device
    # PennyLane's default.qubit simulator runs on CPU; training hybrid on GPU will either fail
    # or silently move tensors in ways that hurt performance/learning.
    device = torch.device('cpu')
    print(f"✓ Using device: {device} (forced for hybrid quantum simulation)\n")
    
    # Load data
    print("Loading dataset...")
    train_loader, test_loader, dataset_info = get_data_loaders(
        dataset_path,
        batch_size=batch_size,
        image_size=64
    )
    
    # Create model
    print("\nCreating Hybrid Quantum-Classical Model...")
    print("Architecture: CNN (8 features) → Quantum Circuit (8 qubits) → Classification")
    model = HybridQuantumClassifier(n_features=8, n_quantum_layers=2)
    
    # Train
    trainer = Trainer(model, device)
    history = trainer.train(
        train_loader, test_loader,
        num_epochs=num_epochs,
        lr=lr,
        model_name='hybrid_quantum_classifier'
    )
    
    return trainer, history


def train_classical_baseline(dataset_path='brain_tumour', batch_size=16, num_epochs=20, lr=0.001):
    """
    Train pure classical CNN for baseline comparison.
    """
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✓ Using device: {device}\n")
    
    # Load data
    print("Loading dataset...")
    train_loader, test_loader, dataset_info = get_data_loaders(
        dataset_path,
        batch_size=batch_size,
        image_size=64
    )
    
    # Create model
    print("\nCreating Classical CNN Baseline...")
    print("Architecture: Pure Classical CNN")
    model = ClassicalCNN()
    
    # Train
    trainer = Trainer(model, device)
    history = trainer.train(
        train_loader, test_loader,
        num_epochs=num_epochs,
        lr=lr,
        model_name='classical_cnn_baseline'
    )
    
    return trainer, history


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train quantum or classical model')
    parser.add_argument('--model', type=str, default='hybrid',
                        choices=['hybrid', 'classical', 'both'],
                        help='Which model to train')
    parser.add_argument('--dataset', type=str, default='brain_tumour',
                        help='Path to dataset')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=16,
                        help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    
    args = parser.parse_args()
    
    if args.model == 'hybrid':
        trainer, history = train_hybrid_model(
            dataset_path=args.dataset,
            batch_size=args.batch_size,
            num_epochs=args.epochs,
            lr=args.lr
        )
    elif args.model == 'classical':
        trainer, history = train_classical_baseline(
            dataset_path=args.dataset,
            batch_size=args.batch_size,
            num_epochs=args.epochs,
            lr=args.lr
        )
    elif args.model == 'both':
        print("\n" + "="*70)
        print("TRAINING HYBRID MODEL FIRST")
        print("="*70)
        trainer_hybrid, history_hybrid = train_hybrid_model(
            dataset_path=args.dataset,
            batch_size=args.batch_size,
            num_epochs=args.epochs,
            lr=args.lr
        )
        
        print("\n" + "="*70)
        print("TRAINING CLASSICAL BASELINE")
        print("="*70)
        trainer_classical, history_classical = train_classical_baseline(
            dataset_path=args.dataset,
            batch_size=args.batch_size,
            num_epochs=args.epochs,
            lr=args.lr
        )
