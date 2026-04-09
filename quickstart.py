"""
Quick Start Script - Run this to get started with the hybrid QML project
"""

import sys
import os
from pathlib import Path

def print_banner():
    """Print project banner."""
    print("""
    
    ╔══════════════════════════════════════════════════════════════════════╗
    ║                                                                      ║
    ║      🧠 Hybrid Quantum-Classical Model for Tumor Detection 🧠      ║
    ║                                                                      ║
    ║          MRI Image → CNN → Quantum Circuit → Classification         ║
    ║                                                                      ║
    ╚══════════════════════════════════════════════════════════════════════╝
    
    """)


def check_dataset():
    """Check if dataset exists."""
    if not Path('brain_tumour').exists():
        print("❌ Dataset not found!")
        print("   Expected directory: brain_tumour/")
        print("   Structure:")
        print("     brain_tumour/")
        print("     ├── notumor/")
        print("     └── pituitary/")
        return False
    
    notumor = list(Path('brain_tumour/notumor').glob('*.*'))
    pituitary = list(Path('brain_tumour/pituitary').glob('*.*'))
    
    print(f"\n✓ Dataset found!")
    print(f"  - No Tumor images: {len(notumor)}")
    print(f"  - Pituitary Tumor images: {len(pituitary)}")
    
    if len(notumor) == 0 or len(pituitary) == 0:
        print("  ⚠ Warning: Some class has no images!")
        return False
    
    return True


def check_dependencies():
    """Check if all dependencies are installed."""
    print("\nChecking dependencies...")
    
    dependencies = {
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'pennylane': 'PennyLane',
        'numpy': 'NumPy',
        'sklearn': 'Scikit-learn',
        'cv2': 'OpenCV',
        'PIL': 'Pillow'
    }
    
    missing = []
    for module, name in dependencies.items():
        try:
            __import__(module)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ❌ {name}")
            missing.append(name)
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print("\nInstall with:")
        print("  pip install -r requirements.txt")
        return False
    
    return True


def get_epochs_input():
    """Get number of epochs from user input."""
    while True:
        try:
            num_epochs = int(input("\nEnter number of epochs for training: "))
            if num_epochs > 0:
                return num_epochs
            else:
                print("❌ Number of epochs must be greater than 0.")
        except ValueError:
            print("❌ Please enter a valid integer.")


def main():
    """Main quick start menu."""
    
    print_banner()
    
    # Check dataset
    print("Step 1: Checking dataset...")
    if not check_dataset():
        print("\n⚠ Please ensure your dataset is in the correct location.")
        return
    
    # Check dependencies
    print("\nStep 2: Checking dependencies...")
    if not check_dependencies():
        print("\n⚠ Please install missing packages.")
        return
    
    print("\n✓ All checks passed!\n")
    
    # Menu
    print("="*70)
    print("QUICK START OPTIONS")
    print("="*70)
    print("""
1. Visualize dataset samples
2. Train hybrid model (20 epochs)
3. Train classical baseline (20 epochs)
4. Train both models (20 epochs each)
5. View available commands
6. Exit
    """)
    
    choice = input("Select an option (1-6): ").strip()
    
    if choice == '1':
        print("\n📊 Visualizing dataset samples...")
        os.system('python dataset.py')
        print("✓ Saved as dataset_samples.png")
    
    elif choice == '2':
        # Get number of epochs from user
        num_epochs = get_epochs_input()
        print("\n🚀 Training hybrid model...")
        print(f"Command: python train.py --model hybrid --epochs {num_epochs}")
        os.system(f'python train.py --model hybrid --epochs {num_epochs} --batch-size 16')
    
    elif choice == '3':
        # Get number of epochs from user
        num_epochs = get_epochs_input()
        print("\n🚀 Training classical baseline...")
        print(f"Command: python train.py --model classical --epochs {num_epochs}")
        os.system(f'python train.py --model classical --epochs {num_epochs} --batch-size 16')
    
    elif choice == '4':
        # Get number of epochs from user
        num_epochs = get_epochs_input()
        print("\n🚀 Training both models...")
        print(f"Command: python train.py --model both --epochs {num_epochs}")
        os.system(f'python train.py --model both --epochs {num_epochs} --batch-size 16')
    
    elif choice == '5':
        print_commands()
    
    elif choice == '6':
        print("Goodbye! 👋")
        sys.exit(0)
    
    else:
        print("❌ Invalid option!")
        return
    
    # Continue prompt
    print("\n" + "="*70)
    again = input("Run another command? (y/n): ").strip().lower()
    if again == 'y':
        main()
    else:
        print("\nThank you for using Hybrid QML! Good luck with your project! 🚀")


def print_commands():
    """Print all available commands."""
    
    print("""
    
╔════════════════════════════════════════════════════════════════════════════╗
║                           AVAILABLE COMMANDS                               ║
╚════════════════════════════════════════════════════════════════════════════╝

📊 DATASET
──────────────────────────────────────────────────────────────────────────────
python dataset.py
    → Visualize sample images from dataset

🎓 TRAINING
──────────────────────────────────────────────────────────────────────────────
python train.py --model hybrid --epochs 20 --batch-size 16 --lr 0.001
    → Train hybrid quantum-classical model
    
python train.py --model classical --epochs 20 --batch-size 16 --lr 0.001
    → Train classical CNN baseline
    
python train.py --model both --epochs 20 --batch-size 16 --lr 0.001
    → Train both models sequentially

📈 EVALUATION
──────────────────────────────────────────────────────────────────────────────
python evaluate.py \\
    --hybrid-model ./outputs/TIMESTAMP/hybrid_quantum_classifier_epoch20_acc0.9234.pth \\
    --classical-model ./outputs/TIMESTAMP/classical_cnn_baseline_epoch20_acc0.8956.pth
    → Evaluate and compare both models
    → Generates: confusion matrices, ROC curves, metrics

🔧 PARAMETER TUNING
──────────────────────────────────────────────────────────────────────────────
python train.py --model hybrid \\
    --epochs 50 \\
    --batch-size 8 \\
    --lr 0.0001
    → More epochs, smaller batch, lower learning rate for better accuracy

📊 OUTPUTS
──────────────────────────────────────────────────────────────────────────────
All outputs are saved in:
    outputs/TIMESTAMP/
    
Generated files:
    - hybrid_quantum_classifier_epochX_accY.pth        (Model checkpoint)
    - hybrid_quantum_classifier_history.json            (Training history)
    - confusion_matrix_hybrid.png                       (Evaluation plot)
    - roc_curve_hybrid.png                              (ROC curve)
    - model_comparison.png                              (vs Classical)

📚 COMPLETE WORKFLOW
──────────────────────────────────────────────────────────────────────────────
1. Visualize samples:
   python dataset.py

2. Train models:
   python train.py --model both --epochs 20

3. Evaluate:
   python evaluate.py --hybrid-model <PATH1> --classical-model <PATH2>

4. View results:
   open outputs/*/confusion_matrix*.png
   open outputs/*/roc_curve*.png

🎯 QUICK EXAMPLES
──────────────────────────────────────────────────────────────────────────────
# Quick test (3 epochs, small batch)
python train.py --model hybrid --epochs 3 --batch-size 8

# Production training (50 epochs)
python train.py --model both --epochs 50 --batch-size 16

# Compare models (find latest checkpoints)
python evaluate.py --hybrid-model outputs/*/hybrid*.pth \\
                   --classical-model outputs/*/classical*.pth

💡 TIPS
──────────────────────────────────────────────────────────────────────────────
• Use --batch-size 8 or --batch-size 32 if training is slow
• CUDA will be auto-detected; check GPU usage with nvidia-smi
• Models are saved in outputs/ directory with timestamps
• Each run is independent; can train multiple models

📖 For more details, see README.md

    """)


if __name__ == "__main__":
    main()
