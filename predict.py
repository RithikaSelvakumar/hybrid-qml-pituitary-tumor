"""
Inference script - Make predictions on new MRI images using trained models
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import os

from model import HybridQuantumClassifier, ClassicalCNN


class Predictor:
    """Make predictions using trained models."""
    
    def __init__(self, model_path, model_type='hybrid', device=None):
        """
        Args:
            model_path: Path to model checkpoint
            model_type: 'hybrid' or 'classical'
            device: torch.device (default: auto-detect)
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        self.model_type = model_type
        
        # Create model
        if model_type == 'hybrid':
            self.model = HybridQuantumClassifier(n_features=8, n_quantum_layers=2)
        elif model_type == 'classical':
            self.model = ClassicalCNN()
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Load checkpoint
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        print(f"✓ Model loaded: {model_path}")
        print(f"  Type: {model_type}")
        print(f"  Device: {self.device}")
        
        # Image transforms
        self.transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
    
    def predict_image(self, image_path, return_features=False):
        """
        Predict tumor class for an image.
        
        Args:
            image_path: Path to MRI image
            return_features: If True, return intermediate features (for hybrid model)
        
        Returns:
            Dictionary with predictions and confidence scores
        """
        
        # Load image
        image = Image.open(image_path)
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Get CNN portion if hybrid model
        if self.model_type == 'hybrid' and return_features:
            with torch.no_grad():
                features = self.model.cnn(image_tensor)
                logits = self.model.fc(self.model.quantum(features))
        else:
            # Standard forward pass
            with torch.no_grad():
                logits = self.model(image_tensor)
        
        # Get probabilities
        probs = F.softmax(logits, dim=1)
        class_probs = probs[0].cpu().numpy()
        
        # Get prediction
        predicted_class = torch.argmax(probs[0]).item()
        confidence = class_probs[predicted_class]
        
        # Class labels
        class_names = {0: "No Tumor", 1: "Pituitary Tumor"}
        
        result = {
            'image_path': str(image_path),
            'predicted_class': predicted_class,
            'predicted_label': class_names[predicted_class],
            'confidence': float(confidence),
            'no_tumor_prob': float(class_probs[0]),
            'tumor_prob': float(class_probs[1]),
            'model_type': self.model_type
        }
        
        if return_features and self.model_type == 'hybrid':
            result['features'] = features[0].cpu().numpy()
        
        return result
    
    def predict_batch(self, image_dir, file_pattern='*.jpg'):
        """
        Batch prediction on all images in directory.
        
        Args:
            image_dir: Directory containing images
            file_pattern: File pattern to match (default: *.jpg)
        
        Returns:
            List of predictions
        """
        image_dir = Path(image_dir)
        image_files = list(image_dir.glob(file_pattern))
        
        if not image_files:
            print(f"No images found matching pattern: {file_pattern}")
            return []
        
        print(f"Found {len(image_files)} images to predict...")
        
        predictions = []
        for image_path in image_files:
            try:
                result = self.predict_image(image_path)
                predictions.append(result)
                print(f"  ✓ {image_path.name}: {result['predicted_label']} "
                      f"({result['confidence']:.2%})")
            except Exception as e:
                print(f"  ❌ {image_path.name}: Error - {e}")
        
        return predictions
    
    def visualize_prediction(self, image_path, save_path=None):
        """
        Visualize prediction with image and probabilities.
        
        Args:
            image_path: Path to MRI image
            save_path: Optional path to save visualization
        """
        
        # Get prediction
        result = self.predict_image(image_path)
        
        # Load original image
        image = Image.open(image_path)
        
        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot image
        ax1.imshow(image, cmap='gray')
        ax1.set_title(f"Input MRI Image\n{image_path}")
        ax1.axis('off')
        
        # Plot probabilities
        classes = ['No Tumor', 'Pituitary Tumor']
        probs = [result['no_tumor_prob'], result['tumor_prob']]
        colors = ['green' if i != result['predicted_class'] else 'red' for i in range(2)]
        
        bars = ax2.bar(classes, probs, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
        ax2.set_ylabel('Probability')
        ax2.set_title(f"Prediction: {result['predicted_label']}\n"
                     f"Confidence: {result['confidence']:.2%}")
        ax2.set_ylim([0, 1])
        ax2.grid(axis='y', alpha=0.3)
        
        # Add probability labels on bars
        for bar, prob in zip(bars, probs):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{prob:.2%}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            print(f"✓ Visualization saved to {save_path}")
        else:
            plt.show()
        
        plt.close()


def main():
    """Interactive interface for inference."""
    
    print("\n")
    print("╔════════════════════════════════════════════════════════════════════╗")
    print("║                                                                    ║")
    print("║        🧠 Brain Tumor Detection - Prediction Module 🧠           ║")
    print("║                                                                    ║")
    print("╚════════════════════════════════════════════════════════════════════╝")
    print()
    
    # Step 1: Select device
    print("Step 1: Select Device")
    print("-" * 70)
    print("Available devices:")
    print("1. GPU (CUDA)" if torch.cuda.is_available() else "1. GPU (CUDA) - NOT AVAILABLE")
    print("2. CPU (Always available)")
    
    while True:
        device_choice = input("\nSelect device (1 or 2) [default: 2]: ").strip() or "2"
        if device_choice in ["1", "2"]:
            if device_choice == "1":
                if torch.cuda.is_available():
                    device = torch.device('cuda')
                    print("✓ Using GPU (CUDA)")
                    break
                else:
                    print("❌ CUDA not available. Please choose CPU (2)")
            else:
                device = torch.device('cpu')
                print("✓ Using CPU")
                break
        else:
            print("❌ Invalid choice. Please enter 1 or 2")
    
    # Step 2: Select model type
    print("\n" + "=" * 70)
    print("Step 2: Select Model Type")
    print("-" * 70)
    print("1. Hybrid Quantum-Classical Model")
    print("2. Classical CNN Model")
    
    while True:
        model_type_choice = input("\nSelect model type (1 or 2) [default: 1]: ").strip() or "1"
        if model_type_choice in ["1", "2"]:
            model_type = 'hybrid' if model_type_choice == "1" else 'classical'
            print(f"✓ Selected: {model_type.upper()} Model")
            break
        else:
            print("❌ Invalid choice. Please enter 1 or 2")
    
    # Step 3: Load model checkpoint
    print("\n" + "=" * 70)
    print("Step 3: Load Model Checkpoint")
    print("-" * 70)
    
    # Find available checkpoints
    output_dir = Path('outputs')
    available_checkpoints = []
    
    if output_dir.exists():
        for folder in output_dir.iterdir():
            if folder.is_dir():
                for model_file in folder.glob('*.pth'):
                    if model_type.lower() in model_file.stem.lower():
                        available_checkpoints.append(str(model_file))
    
    if available_checkpoints:
        print("\nAvailable checkpoints:")
        for idx, checkpoint in enumerate(available_checkpoints, 1):
            print(f"{idx}. {checkpoint}")
        
        while True:
            try:
                choice = input(f"\nSelect checkpoint (1-{len(available_checkpoints)}) or enter custom path: ").strip()
                if choice.isdigit() and 1 <= int(choice) <= len(available_checkpoints):
                    checkpoint_path = available_checkpoints[int(choice) - 1]
                    break
                else:
                    # User entered custom path
                    checkpoint_path = choice
                    if os.path.exists(checkpoint_path):
                        break
                    else:
                        print(f"❌ File not found: {checkpoint_path}")
            except Exception as e:
                print(f"❌ Error: {e}")
    else:
        print("No available checkpoints found. Enter path manually.")
        while True:
            checkpoint_path = input("\nEnter checkpoint path: ").strip()
            if os.path.exists(checkpoint_path):
                break
            else:
                print(f"❌ File not found: {checkpoint_path}")
    
    print(f"✓ Selected checkpoint: {checkpoint_path}")
    
    # Step 4: Load model
    print("\n" + "=" * 70)
    print("Loading model...")
    print("-" * 70)
    
    try:
        predictor = Predictor(checkpoint_path, model_type=model_type, device=device)
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Step 5: Choose prediction mode
    print("\n" + "=" * 70)
    print("Step 4: Select Prediction Mode")
    print("-" * 70)
    print("1. Single Image Prediction")
    print("2. Batch Prediction (Multiple Images)")
    
    while True:
        mode_choice = input("\nSelect mode (1 or 2) [default: 1]: ").strip() or "1"
        if mode_choice in ["1", "2"]:
            break
        else:
            print("❌ Invalid choice. Please enter 1 or 2")
    
    # Single image prediction
    if mode_choice == "1":
        print("\n" + "=" * 70)
        print("Step 5: Single Image Prediction")
        print("-" * 70)
        
        while True:
            image_path = input("\nEnter image path: ").strip()
            if os.path.exists(image_path):
                break
            else:
                print(f"❌ File not found: {image_path}")
        
        # Visualization
        visualize = False
        while True:
            visualize_choice = input("\nVisualize prediction? (y/n) [default: y]: ").strip().lower() or "y"
            if visualize_choice in ["y", "yes"]:
                visualize = True
                break
            elif visualize_choice in ["n", "no"]:
                visualize = False
                break
            else:
                print("❌ Invalid choice. Please enter y or n")
        
        # Make prediction
        print(f"\n{'='*70}")
        print(f"Predicting: {image_path}")
        print(f"{'='*70}\n")
        
        try:
            result = predictor.predict_image(image_path)
            
            print("Prediction Results:")
            print("-" * 70)
            print(f"Predicted Label: {result['predicted_label']}")
            print(f"Confidence: {result['confidence']:.2%}")
            print(f"No Tumor Probability: {result['no_tumor_prob']:.4f}")
            print(f"Tumor Probability: {result['tumor_prob']:.4f}")
            print()
            
            if visualize:
                predictor.visualize_prediction(image_path)
        
        except Exception as e:
            print(f"❌ Error making prediction: {e}")
    
    # Batch prediction
    elif mode_choice == "2":
        print("\n" + "=" * 70)
        print("Step 5: Batch Prediction")
        print("-" * 70)
        
        while True:
            batch_dir = input("\nEnter directory path with images: ").strip()
            if os.path.isdir(batch_dir):
                break
            else:
                print(f"❌ Directory not found: {batch_dir}")
        
        # File pattern
        pattern = input("\nEnter file pattern [default: *.jpg]: ").strip() or "*.jpg"
        
        # Visualization
        visualize = False
        while True:
            visualize_choice = input("\nVisualize predictions? (y/n) [default: n]: ").strip().lower() or "n"
            if visualize_choice in ["y", "yes"]:
                visualize = True
                break
            elif visualize_choice in ["n", "no"]:
                visualize = False
                break
            else:
                print("❌ Invalid choice. Please enter y or n")
        
        # Make predictions
        print(f"\n{'='*70}")
        print(f"Batch Prediction: {batch_dir}")
        print(f"{'='*70}\n")
        
        try:
            predictions = predictor.predict_batch(batch_dir, file_pattern=pattern)
            
            if predictions:
                # Summary statistics
                tumor_count = sum(1 for p in predictions if p['predicted_class'] == 1)
                no_tumor_count = len(predictions) - tumor_count
                avg_confidence = np.mean([p['confidence'] for p in predictions])
                
                print(f"\n{'='*70}")
                print(f"Summary:")
                print(f"  • Total images: {len(predictions)}")
                print(f"  • Tumor detected: {tumor_count}")
                print(f"  • No tumor: {no_tumor_count}")
                print(f"  • Average confidence: {avg_confidence:.2%}")
                print(f"{'='*70}\n")
                
                if visualize:
                    for prediction in predictions:
                        predictor.visualize_prediction(prediction['image_path'])
        
        except Exception as e:
            print(f"❌ Error in batch prediction: {e}")
    
    print("\n✓ Done!")
    print()


if __name__ == "__main__":
    main()
