"""
Hybrid Quantum-Classical Model for Pituitary Tumor Detection

Architecture:
MRI Image → CNN Feature Extractor → Quantum Classifier → Tumor / No Tumor
"""

import torch
import torch.nn as nn
import pennylane as qml
import numpy as np


class CNNFeatureExtractor(nn.Module):
    """
    Classical CNN for feature extraction.
    
    Reduces image dimension and extracts relevant features.
    Input: (batch, 1, 64, 64)
    Output: (batch, num_features)
    """
    
    def __init__(self, num_features=8):
        """
        Args:
            num_features (int): Number of features to extract (default: 8)
        """
        super(CNNFeatureExtractor, self).__init__()
        self.num_features = num_features
        
        # First convolutional block
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # 64x64 → 32x32
        
        # Second convolutional block
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # 32x32 → 16x16
        
        # Third convolutional block
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)  # 16x16 → 8x8
        
        # Flatten and dense layer for feature extraction
        # After 3 pooling: 8x8x64 = 4096
        self.fc1 = nn.Linear(64 * 8 * 8, 64)
        self.relu4 = nn.ReLU()
        
        # Output features (will be input to quantum circuit)
        self.fc2 = nn.Linear(64, num_features)
    
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, 1, 64, 64)
        
        Returns:
            features: Tensor of shape (batch_size, num_features)
        """
        # Conv block 1
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        
        # Conv block 2
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        
        # Conv block 3
        x = self.conv3(x)
        x = self.relu3(x)
        x = self.pool3(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Dense layers
        x = self.fc1(x)
        x = self.relu4(x)
        x = self.fc2(x)
        
        # Normalize features to [-1, 1] for quantum encoding
        x = torch.tanh(x)
        
        return x


class QuantumLayer(nn.Module):
    """
    Quantum layer using PennyLane and PyTorch integration.
    
    Uses angle encoding for data encoding and variational quantum circuit for classification.
    """
    
    def __init__(self, n_qubits, n_layers=2, device_name='default.qubit'):
        """
        Args:
            n_qubits (int): Number of qubits = number of input features
            n_layers (int): Number of entanglement layers (default: 2)
            device_name (str): PennyLane device name
        """
        super(QuantumLayer, self).__init__()
        
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.dev = qml.device(device_name, wires=n_qubits)
        
        # Trainable parameters: (n_layers, n_qubits, 2) for (RY, RZ)
        # Small init helps avoid barren plateaus early on.
        self.qlayer_weights = nn.Parameter(0.01 * torch.randn(n_layers, n_qubits, 2))

        # Build a Torch-differentiable QNode once (not per forward call).
        @qml.qnode(self.dev, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            # Data Encoding Layer - Angle Encoding
            for i in range(self.n_qubits):
                qml.RY(inputs[i] * np.pi, wires=i)

            # Variational Layers
            for layer_idx in range(self.n_layers):
                # Rotation layer
                for i in range(self.n_qubits):
                    qml.RY(weights[layer_idx, i, 0], wires=i)
                    qml.RZ(weights[layer_idx, i, 1], wires=i)

                # Entanglement layer (CNOT chain)
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])  # Wrap around

            # Measure all qubits to provide richer features downstream
            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

        self._circuit = circuit
    
    def forward(self, x):
        """
        Process batch through quantum layer.
        
        Args:
            x: Input tensor of shape (batch_size, n_qubits)
        
        Returns:
            output: Tensor of shape (batch_size, 1)
        """
        # PennyLane's default.qubit simulator runs on CPU.
        # Keep the quantum computation on CPU to preserve autograd.
        x_cpu = x.to("cpu")
        weights_cpu = self.qlayer_weights.to("cpu")

        results = []
        for i in range(x_cpu.shape[0]):
            sample_out = self._circuit(x_cpu[i], weights_cpu)
            # When the QNode returns multiple measurements, PennyLane returns a Python
            # list/tuple of Torch scalars. Convert it to a single 1D tensor.
            if isinstance(sample_out, (list, tuple)):
                sample_out = torch.stack(list(sample_out), dim=0)
            results.append(sample_out)

        # (batch_size, n_qubits)
        output_cpu = torch.stack(results, dim=0).to(dtype=torch.float32)

        # Move back to the incoming tensor's device for the rest of the model
        return output_cpu.to(x.device)


class HybridQuantumClassifier(nn.Module):
    """
    Hybrid Quantum-Classical Model for Binary Classification.
    
    Pipeline:
    Image → CNN Feature Extractor (8 features) 
         → Quantum Circuit (8 qubits)
         → Measurement (expectation value)
         → Classical Dense Layer
         → Binary Classification (Tumor / No Tumor)
    """
    
    def __init__(self, n_features=8, n_quantum_layers=2, device_name='default.qubit'):
        """
        Args:
            n_features (int): Number of features from CNN (= number of qubits)
            n_quantum_layers (int): Number of variational layers in quantum circuit
            device_name (str): PennyLane device name
        """
        super(HybridQuantumClassifier, self).__init__()
        
        self.n_features = n_features
        
        # Classical feature extractor
        self.cnn = CNNFeatureExtractor(num_features=n_features)
        
        # Quantum classifier
        self.quantum = QuantumLayer(
            n_qubits=n_features,
            n_layers=n_quantum_layers,
            device_name=device_name
        )
        
        # Classical post-quantum processing
        # Convert quantum expectation values (n_features) to logits
        self.fc = nn.Linear(n_features, 2)  # Output: [logit_no_tumor, logit_tumor]
    
    def forward(self, x):
        """
        Forward pass through hybrid model.
        
        Args:
            x: Input tensor of shape (batch_size, 1, 64, 64)
        
        Returns:
            logits: Tensor of shape (batch_size, 2) with class logits
        """
        # Extract features using CNN
        features = self.cnn(x)  # (batch_size, n_features)
        
        # Pass through quantum circuit
        quantum_output = self.quantum(features)  # (batch_size, 1)
        
        # Final classification layer
        logits = self.fc(quantum_output)  # (batch_size, 2)
        
        return logits


class ClassicalCNN(nn.Module):
    """
    Pure Classical CNN for Baseline Comparison.
    """
    
    def __init__(self):
        super(ClassicalCNN, self).__init__()
        
        # Same CNN structure as feature extractor
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Fully connected layers
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.relu4 = nn.ReLU()
        
        self.fc2 = nn.Linear(128, 64)
        self.relu5 = nn.ReLU()
        
        self.fc3 = nn.Linear(64, 2)  # Binary classification
    
    def forward(self, x):
        # Conv block 1
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        
        # Conv block 2
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        
        # Conv block 3
        x = self.conv3(x)
        x = self.relu3(x)
        x = self.pool3(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Dense layers
        x = self.fc1(x)
        x = self.relu4(x)
        
        x = self.fc2(x)
        x = self.relu5(x)
        
        x = self.fc3(x)
        
        return x


if __name__ == "__main__":
    # Test models
    print("Testing Hybrid Quantum-Classical Model...")
    
    # Create models
    hybrid_model = HybridQuantumClassifier(n_features=8, n_quantum_layers=2)
    classical_model = ClassicalCNN()
    
    # Create dummy input (batch_size=2, channels=1, height=64, width=64)
    dummy_input = torch.randn(2, 1, 64, 64)
    
    print("\n1. Hybrid Model (CNN + Quantum):")
    hybrid_output = hybrid_model(dummy_input)
    print(f"   Input shape: {dummy_input.shape}")
    print(f"   Output shape: {hybrid_output.shape}")
    print(f"   Output: {hybrid_output}")
    
    print("\n2. Classical Model (Pure CNN):")
    classical_output = classical_model(dummy_input)
    print(f"   Input shape: {dummy_input.shape}")
    print(f"   Output shape: {classical_output.shape}")
    print(f"   Output: {classical_output}")
    
    # Count parameters
    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nModel Parameters:")
    print(f"   Hybrid Model: {count_parameters(hybrid_model):,}")
    print(f"   Classical Model: {count_parameters(classical_model):,}")
