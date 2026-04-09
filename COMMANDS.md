# Quick Commands - Pituitary Tumor Detection with QML

## Installation

```bash
# Install all dependencies
pip install -r requirements.txt

# Verify installation
python -c "import torch; import pennylane; print('✓ All packages installed')"
```

## Running the Quick Start Menu

```bash
# Interactive menu with all options
python quickstart.py
```

## Dataset Operations

```bash
# Visualize sample images from dataset
python dataset.py
```

**Output**: `dataset_samples.png`

## Training Models

### Train Hybrid Quantum-Classical Model

```bash
# Basic training (20 epochs)
python train.py --model hybrid --epochs 20

# With custom parameters
python train.py --model hybrid \
    --epochs 50 \
    --batch-size 16 \
    --lr 0.001 \
    --dataset brain_tumour

# Quick test (3 epochs)
python train.py --model hybrid --epochs 3 --batch-size 8
```

### Train Classical CNN Baseline

```bash
# Basic training
python train.py --model classical --epochs 20

# With custom parameters
python train.py --model classical \
    --epochs 50 \
    --batch-size 16 \
    --lr 0.001
```

### Train Both Models

```bash
# Train hybrid and classical models sequentially
python train.py --model both --epochs 20

# Production training (50 epochs)
python train.py --model both --epochs 50 --batch-size 16 --lr 0.001
```

### Training Parameters Reference

```
--model          Model to train: hybrid | classical | both (default: hybrid)
--epochs         Number of training epochs (default: 20)
--batch-size     Batch size for training (default: 16)
--lr             Learning rate (default: 0.001)
--dataset        Path to dataset directory (default: brain_tumour)
```

## Model Evaluation & Comparison

### After Training, Find Your Model Checkpoints

```bash
# Navigate to outputs directory
cd outputs/

# List available checkpoints (replace TIMESTAMP with actual timestamp)
ls TIMESTAMP/

# You'll see files like:
# - hybrid_quantum_classifier_epoch20_acc0.9234.pth
# - classical_cnn_baseline_epoch20_acc0.8956.pth
```

### Evaluate Models

```bash
# Evaluate both models (basic)
python evaluate.py \
    --hybrid-model outputs/TIMESTAMP/hybrid_quantum_classifier_epoch20_acc0.9234.pth \
    --classical-model outputs/TIMESTAMP/classical_cnn_baseline_epoch20_acc0.8956.pth

# With custom batch size
python evaluate.py \
    --hybrid-model outputs/TIMESTAMP/hybrid_quantum_classifier_epoch20_acc0.9234.pth \
    --classical-model outputs/TIMESTAMP/classical_cnn_baseline_epoch20_acc0.8956.pth \
    --batch-size 32
```

## Making Predictions

### Single Image Prediction

```bash
# Predict on single image
python predict.py \
    --checkpoint outputs/TIMESTAMP/hybrid_quantum_classifier_epoch20_acc0.9234.pth \
    --model hybrid \
    --image path/to/mri_image.jpg

# With visualization
python predict.py \
    --checkpoint outputs/TIMESTAMP/hybrid_quantum_classifier_epoch20_acc0.9234.pth \
    --model hybrid \
    --image path/to/mri_image.jpg \
    --visualize
```

### Batch Prediction

```bash
# Predict on all images in directory
python predict.py \
    --checkpoint outputs/TIMESTAMP/hybrid_quantum_classifier_epoch20_acc0.9234.pth \
    --model hybrid \
    --batch-dir ./test_images

# With custom file pattern
python predict.py \
    --checkpoint outputs/TIMESTAMP/hybrid_quantum_classifier_epoch20_acc0.9234.pth \
    --model hybrid \
    --batch-dir ./test_images \
    --pattern "*.png"

# Batch with visualizations
python predict.py \
    --checkpoint outputs/TIMESTAMP/hybrid_quantum_classifier_epoch20_acc0.9234.pth \
    --model hybrid \
    --batch-dir ./test_images \
    --visualize
```

## Complete Workflows

### Workflow 1: Quick Test (5 minutes)

```bash
# 1. Visualize dataset
python dataset.py

# 2. Quick training (3 epochs only)
python train.py --model hybrid --epochs 3 --batch-size 8

# 3. View results in outputs/ folder
```

### Workflow 2: Full Training & Comparison (1-2 hours)

```bash
# 1. Visualize dataset
python dataset.py

# 2. Train both models (20 epochs)
python train.py --model both --epochs 20 --batch-size 16

# 3. Find latest model checkpoints in outputs/TIMESTAMP/
cd outputs/TIMESTAMP/
ls -la *.pth

# 4. Evaluate and compare
python ../../evaluate.py \
    --hybrid-model hybrid_quantum_classifier_epoch20_acc*.pth \
    --classical-model classical_cnn_baseline_epoch20_acc*.pth

# 5. Check generated plots
# - confusion_matrix_hybrid.png
# - roc_curve_hybrid.png
# - model_comparison.png
```

### Workflow 3: Production Training (2-4 hours)

```bash
# 1. High-quality training
python train.py --model both \
    --epochs 50 \
    --batch-size 16 \
    --lr 0.0005

# 2. Evaluate
python evaluate.py \
    --hybrid-model <PATH_TO_HYBRID_MODEL> \
    --classical-model <PATH_TO_CLASSICAL_MODEL> \
    --batch-size 32

# 3. Make predictions on new data
python predict.py \
    --checkpoint <PATH_TO_BEST_MODEL> \
    --model hybrid \
    --batch-dir ./new_data \
    --visualize
```

## Troubleshooting Commands

```bash
# Check if GPU is available
python -c "import torch; print('GPU:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

# Check GPU memory
nvidia-smi

# Verify PennyLane installation
python -c "import pennylane; print('PennyLane version:', pennylane.__version__)"

# Test model loading
python -c "from model import HybridQuantumClassifier; m = HybridQuantumClassifier(); print('✓ Models load successfully')"

# Check dataset structure
python -c "from pathlib import Path; import os; print('Dataset files:'); os.system('find brain_tumour -type f | head -10')"
```

## Advanced Commands

### Custom Training with Python Script

```python
# Create a file: custom_train.py
from train import train_hybrid_model

trainer, history = train_hybrid_model(
    dataset_path='brain_tumour',
    batch_size=8,
    num_epochs=100,
    lr=0.0001
)
```

```bash
python custom_train.py
```

### Monitor Training with TensorBoard

```bash
# Start TensorBoard (if SummaryWriter implemented)
tensorboard --logdir=./outputs/
```

### Generate Report

```python
# Create: generate_report.py
import json
from pathlib import Path

# Load training history
history_path = 'outputs/TIMESTAMP/hybrid_quantum_classifier_history.json'
with open(history_path) as f:
    history = json.load(f)

# Print summary
print(f"Best Accuracy: {max(history['test_acc']):.4f}")
print(f"Final Accuracy: {history['test_acc'][-1]:.4f}")
print(f"Total Epochs: {len(history['test_acc'])}")
```

```bash
python generate_report.py
```

## Output File Locations

```
outputs/
└── TIMESTAMP_FOLDER/
    ├── hybrid_quantum_classifier_epochX_accY.pth
    ├── hybrid_quantum_classifier_history.json
    ├── classical_cnn_baseline_epochX_accY.pth
    ├── classical_cnn_baseline_history.json
    ├── confusion_matrix_hybrid.png
    ├── roc_curve_hybrid.png
    ├── confusion_matrix_classical.png
    ├── roc_curve_classical.png
    └── model_comparison.png
```

## Quick Reference Guide

| Task | Command |
|------|---------|
| Interactive Menu | `python quickstart.py` |
| View Samples | `python dataset.py` |
| Train Hybrid (Quick) | `python train.py --model hybrid --epochs 3 --batch-size 8` |
| Train Hybrid (Normal) | `python train.py --model hybrid --epochs 20` |
| Train Classical | `python train.py --model classical --epochs 20` |
| Train Both | `python train.py --model both --epochs 20` |
| Evaluate | `python evaluate.py --hybrid-model <PATH1> --classical-model <PATH2>` |
| Predict Single | `python predict.py --checkpoint <MODEL> --image <IMG>` |
| Predict Batch | `python predict.py --checkpoint <MODEL> --batch-dir <DIR>` |
| Check GPU | `nvidia-smi` or `python -c "import torch; print(torch.cuda.is_available())"` |
| View Help | `python train.py --help` |

## Tips & Tricks

```bash
# Speed up training with larger batch size
python train.py --model hybrid --batch-size 32 --epochs 10

# Slower but potentially better results
python train.py --model hybrid --batch-size 8 --epochs 50 --lr 0.0001

# Run multiple trainings with different seeds (create a loop)
for i in {1..3}; do
    python train.py --model hybrid --epochs 20
done

# Find best checkpoint
find outputs -name "*.pth" -exec ls -lh {} \; | sort -k5 -h | tail -5

# Copy best model
cp outputs/*/hybrid_quantum_classifier_epoch*_acc*.pth best_model.pth
```

---

**Need Help?** See README.md for detailed documentation!
