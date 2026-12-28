import numpy as np
import json
import os

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:
    class DiabetesNN(nn.Module):
        """
        Deep Neural Network (Multi-Layer Perceptron) for Diabetes Risk Prediction.
        Architecture:
        - Input: 8 features
        - Hidden Layer 1: 32 units + BatchNorm + ReLU + Dropout(0.2)
        - Hidden Layer 2: 16 units + ReLU + Dropout(0.1)
        - Hidden Layer 3: 8 units + ReLU
        - Output Layer: 1 unit + Sigmoid
        """
        def __init__(self, input_dim=8):
            super(DiabetesNN, self).__init__()
            self.fc1 = nn.Linear(input_dim, 32)
            self.bn1 = nn.BatchNorm1d(32)
            self.relu1 = nn.ReLU()
            self.dropout1 = nn.Dropout(0.2)

            self.fc2 = nn.Linear(32, 16)
            self.relu2 = nn.ReLU()
            self.dropout2 = nn.Dropout(0.1)

            self.fc3 = nn.Linear(16, 8)
            self.relu3 = nn.ReLU()

            self.out = nn.Linear(8, 1)
            self.sigmoid = nn.Sigmoid()

        def forward(self, x):
            x = self.fc1(x)
            x = self.bn1(x)
            x = self.relu1(x)
            x = self.dropout1(x)

            x = self.fc2(x)
            x = self.relu2(x)
            x = self.dropout2(x)

            x = self.fc3(x)
            x = self.relu3(x)

            x = self.out(x)
            x = self.sigmoid(x)
            return x


class NumpyMLP:
    """
    Production-ready pure NumPy Multi-Layer Perceptron.
    Guarantees fast, robust inference without external deep learning framework lock-in.
    """
    def __init__(self, layer_sizes=[8, 32, 16, 8, 1]):
        self.layer_sizes = layer_sizes
        self.weights = []
        self.biases = []
        self.fitted = False
        
        # He / Xavier initialization
        for i in range(len(layer_sizes) - 1):
            w = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(2.0 / layer_sizes[i])
            b = np.zeros((1, layer_sizes[i+1]))
            self.weights.append(w)
            self.biases.append(b)

    @staticmethod
    def relu(z):
        return np.maximum(0, z)

    @staticmethod
    def relu_deriv(z):
        return (z > 0).astype(float)

    @staticmethod
    def sigmoid(z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def forward(self, X):
        self.activations = [X]
        self.zs = []
        
        curr = X
        for i in range(len(self.weights) - 1):
            z = np.dot(curr, self.weights[i]) + self.biases[i]
            self.zs.append(z)
            curr = self.relu(z)
            self.activations.append(curr)

        # Output layer
        z_out = np.dot(curr, self.weights[-1]) + self.biases[-1]
        self.zs.append(z_out)
        curr = self.sigmoid(z_out)
        self.activations.append(curr)
        return curr

    def train(self, X, y, epochs=500, lr=0.01, batch_size=32, l2_reg=0.001):
        num_samples = X.shape[0]
        y = y.reshape(-1, 1)

        for epoch in range(epochs):
            indices = np.random.permutation(num_samples)
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            for start_idx in range(0, num_samples, batch_size):
                end_idx = min(start_idx + batch_size, num_samples)
                xb = X_shuffled[start_idx:end_idx]
                yb = y_shuffled[start_idx:end_idx]
                m = xb.shape[0]

                # Forward
                pred = self.forward(xb)

                # Backward pass
                deltas = [pred - yb]  # dL/dz for sigmoid with BCE loss
                
                # Hidden layers backward
                for l in range(len(self.weights) - 2, -1, -1):
                    delta = np.dot(deltas[0], self.weights[l+1].T) * self.relu_deriv(self.zs[l])
                    deltas.insert(0, delta)

                # Gradient step with L2 regularization
                for l in range(len(self.weights)):
                    dw = (np.dot(self.activations[l].T, deltas[l]) / m) + l2_reg * self.weights[l]
                    db = np.sum(deltas[l], axis=0, keepdims=True) / m
                    self.weights[l] -= lr * dw
                    self.biases[l] -= lr * db

        self.fitted = True

    def predict_proba(self, X):
        return self.forward(X)

    def predict(self, X, threshold=0.5):
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)

    def save(self, filepath):
        data = {
            "layer_sizes": self.layer_sizes,
            "weights": [w.tolist() for w in self.weights],
            "biases": [b.tolist() for b in self.biases]
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def load(self, filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.layer_sizes = data["layer_sizes"]
        self.weights = [np.array(w) for w in data["weights"]]
        self.biases = [np.array(b) for b in data["biases"]]
        self.fitted = True
