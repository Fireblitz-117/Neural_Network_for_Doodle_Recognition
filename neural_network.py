import numpy as np
import pickle
from typing import List, Tuple, Callable


class NeuralNetwork:
    """
    A feedforward neural network implementation based on Sebastian Lague's design.
    Supports backpropagation training with mini-batches.
    """
    
    def __init__(self, layer_sizes: List[int], activation='sigmoid', learning_rate=0.01):
        """
        Initialize the neural network.
        
        Args:
            layer_sizes: List of integers representing the size of each layer
                        e.g., [784, 128, 64, 10] for MNIST
            activation: Activation function to use ('sigmoid', 'relu', 'tanh')
            learning_rate: Learning rate for gradient descent
        """
        self.layer_sizes = layer_sizes
        self.num_layers = len(layer_sizes)
        self.learning_rate = learning_rate
        
        # Initialize weights and biases
        self.weights = []
        self.biases = []
        
        # Use Xavier/He initialization for better convergence
        for i in range(len(layer_sizes) - 1):
            # Xavier initialization
            limit = np.sqrt(6 / (layer_sizes[i] + layer_sizes[i + 1]))
            w = np.random.uniform(-limit, limit, (layer_sizes[i], layer_sizes[i + 1]))
            b = np.zeros((1, layer_sizes[i + 1]))
            
            self.weights.append(w)
            self.biases.append(b)
        
        # Set activation function
        self.set_activation(activation)
        
        # Training metrics
        self.cost_history = []
        
    def set_activation(self, activation: str):
        """Set the activation function and its derivative."""
        if activation == 'sigmoid':
            self.activation = self._sigmoid
            self.activation_derivative = self._sigmoid_derivative
        elif activation == 'relu':
            self.activation = self._relu
            self.activation_derivative = self._relu_derivative
        elif activation == 'tanh':
            self.activation = self._tanh
            self.activation_derivative = self._tanh_derivative
        else:
            raise ValueError(f"Unknown activation function: {activation}")
    
    # Activation functions and their derivatives
    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def _sigmoid_derivative(self, x):
        s = self._sigmoid(x)
        return s * (1 - s)
    
    def _relu(self, x):
        return np.maximum(0, x)
    
    def _relu_derivative(self, x):
        return (x > 0).astype(float)
    
    def _tanh(self, x):
        return np.tanh(x)
    
    def _tanh_derivative(self, x):
        return 1 - np.tanh(x) ** 2
    
    def _softmax(self, x):
        """Softmax activation for output layer."""
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    def forward(self, inputs: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Forward pass through the network.
        
        Args:
            inputs: Input data of shape (batch_size, input_size)
            
        Returns:
            activations: List of activations for each layer (including input)
            weighted_inputs: List of weighted inputs (z values) for each layer
        """
        activations = [inputs]
        weighted_inputs = []
        
        current_activation = inputs
        
        for i in range(len(self.weights)):
            # Calculate weighted input: z = W * a + b
            z = np.dot(current_activation, self.weights[i]) + self.biases[i]
            weighted_inputs.append(z)
            
            # Apply activation function (softmax for output layer)
            if i == len(self.weights) - 1:
                current_activation = self._softmax(z)
            else:
                current_activation = self.activation(z)
            
            activations.append(current_activation)
        
        return activations, weighted_inputs
    
    def predict(self, inputs: np.ndarray) -> np.ndarray:
        """
        Make predictions on input data.
        
        Args:
            inputs: Input data of shape (batch_size, input_size) or (input_size,)
            
        Returns:
            Predicted class labels
        """
        # Handle single sample
        if inputs.ndim == 1:
            inputs = inputs.reshape(1, -1)
        
        activations, _ = self.forward(inputs)
        output = activations[-1]
        
        return np.argmax(output, axis=1)
    
    def calculate_outputs(self, inputs: np.ndarray) -> np.ndarray:
        """
        Calculate output activations (probabilities) for given inputs.
        
        Args:
            inputs: Input data
            
        Returns:
            Output layer activations (probabilities)
        """
        if inputs.ndim == 1:
            inputs = inputs.reshape(1, -1)
        
        activations, _ = self.forward(inputs)
        return activations[-1]
    
    def backward(self, activations: List[np.ndarray], weighted_inputs: List[np.ndarray], 
                 targets: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Backward pass (backpropagation) to calculate gradients.
        
        Args:
            activations: List of activations from forward pass
            weighted_inputs: List of weighted inputs from forward pass
            targets: Target values (one-hot encoded)
            
        Returns:
            weight_gradients: Gradients for weights
            bias_gradients: Gradients for biases
        """
        batch_size = targets.shape[0]
        
        weight_gradients = [np.zeros_like(w) for w in self.weights]
        bias_gradients = [np.zeros_like(b) for b in self.biases]
        
        # Output layer error (for softmax + cross-entropy)
        delta = activations[-1] - targets
        
        # Backpropagate through layers
        for i in range(len(self.weights) - 1, -1, -1):
            # Calculate gradients
            weight_gradients[i] = np.dot(activations[i].T, delta) / batch_size
            bias_gradients[i] = np.sum(delta, axis=0, keepdims=True) / batch_size
            
            # Propagate error to previous layer
            if i > 0:
                delta = np.dot(delta, self.weights[i].T) * self.activation_derivative(weighted_inputs[i - 1])
        
        return weight_gradients, bias_gradients
    
    def update_parameters(self, weight_gradients: List[np.ndarray], 
                         bias_gradients: List[np.ndarray]):
        """Update weights and biases using calculated gradients."""
        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * weight_gradients[i]
            self.biases[i] -= self.learning_rate * bias_gradients[i]
    
    def train_batch(self, inputs: np.ndarray, targets: np.ndarray) -> float:
        """
        Train on a single batch of data.
        
        Args:
            inputs: Input data
            targets: Target labels (one-hot encoded)
            
        Returns:
            Cost (loss) for this batch
        """
        # Forward pass
        activations, weighted_inputs = self.forward(inputs)
        
        # Calculate cost (cross-entropy)
        predictions = activations[-1]
        cost = self.cross_entropy_cost(predictions, targets)
        
        # Backward pass
        weight_gradients, bias_gradients = self.backward(activations, weighted_inputs, targets)
        
        # Update parameters
        self.update_parameters(weight_gradients, bias_gradients)
        
        return cost
    
    def cross_entropy_cost(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        """Calculate cross-entropy cost."""
        epsilon = 1e-15  # To avoid log(0)
        predictions = np.clip(predictions, epsilon, 1 - epsilon)
        return -np.mean(np.sum(targets * np.log(predictions), axis=1))
    
    def train(self, train_inputs: np.ndarray, train_targets: np.ndarray,
              epochs: int, batch_size: int = 32, verbose: bool = True,
              validation_data: Tuple[np.ndarray, np.ndarray] = None):
        """
        Train the neural network.
        
        Args:
            train_inputs: Training input data
            train_targets: Training target labels (one-hot encoded)
            epochs: Number of training epochs
            batch_size: Size of mini-batches
            verbose: Whether to print progress
            validation_data: Optional (val_inputs, val_targets) for validation
        """
        n_samples = train_inputs.shape[0]
        n_batches = n_samples // batch_size
        
        for epoch in range(epochs):
            # Shuffle training data
            indices = np.random.permutation(n_samples)
            train_inputs_shuffled = train_inputs[indices]
            train_targets_shuffled = train_targets[indices]
            
            epoch_cost = 0
            
            # Train on mini-batches
            for batch_idx in range(n_batches):
                start_idx = batch_idx * batch_size
                end_idx = start_idx + batch_size
                
                batch_inputs = train_inputs_shuffled[start_idx:end_idx]
                batch_targets = train_targets_shuffled[start_idx:end_idx]
                
                batch_cost = self.train_batch(batch_inputs, batch_targets)
                epoch_cost += batch_cost
            
            avg_cost = epoch_cost / n_batches
            self.cost_history.append(avg_cost)
            
            if verbose and (epoch + 1) % 10 == 0:
                train_acc = self.evaluate(train_inputs, np.argmax(train_targets, axis=1))
                
                output = f"Epoch {epoch + 1}/{epochs} - Loss: {avg_cost:.4f} - Train Acc: {train_acc:.2f}%"
                
                if validation_data is not None:
                    val_inputs, val_targets = validation_data
                    val_acc = self.evaluate(val_inputs, val_targets)
                    output += f" - Val Acc: {val_acc:.2f}%"
                
                print(output)
    
    def evaluate(self, inputs: np.ndarray, targets: np.ndarray) -> float:
        """
        Evaluate accuracy on given data.
        
        Args:
            inputs: Input data
            targets: Target labels (NOT one-hot encoded)
            
        Returns:
            Accuracy percentage
        """
        predictions = self.predict(inputs)
        accuracy = np.mean(predictions == targets) * 100
        return accuracy
    
    def save(self, filepath: str):
        """Save the neural network to a file."""
        # Determine activation name
        if self.activation == self._sigmoid:
            activation_name = 'sigmoid'
        elif self.activation == self._relu:
            activation_name = 'relu'
        elif self.activation == self._tanh:
            activation_name = 'tanh'
        else:
            activation_name = 'sigmoid'  # Default fallback

        model_data = {
            'layer_sizes': self.layer_sizes,
            'weights': self.weights,
            'biases': self.biases,
            'learning_rate': self.learning_rate,
            'cost_history': self.cost_history,
            'activation': activation_name
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Model saved to {filepath}")
    
    @staticmethod
    def load(filepath: str) -> 'NeuralNetwork':
        """Load a neural network from a file."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        # Get activation function (default to sigmoid for backwards compatibility)
        activation = model_data.get('activation', 'sigmoid')

        nn = NeuralNetwork(model_data['layer_sizes'],
                          activation=activation,
                          learning_rate=model_data['learning_rate'])
        nn.weights = model_data['weights']
        nn.biases = model_data['biases']
        nn.cost_history = model_data['cost_history']

        print(f"Model loaded from {filepath}")
        return nn


def one_hot_encode(labels: np.ndarray, num_classes: int) -> np.ndarray:
    """Convert integer labels to one-hot encoded format."""
    one_hot = np.zeros((labels.shape[0], num_classes))
    one_hot[np.arange(labels.shape[0]), labels] = 1
    return one_hot


if __name__ == "__main__":
    # Example usage with dummy data
    print("Neural Network Implementation - Based on Sebastian Lague's Design")
    print("=" * 60)
    
    # Create a simple dataset (XOR problem as example)
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0, 1, 1, 0])
    y_one_hot = one_hot_encode(y, 2)
    
    # Create network
    nn = NeuralNetwork([2, 4, 2], activation='sigmoid', learning_rate=0.5)
    
    print("\nTraining on XOR problem...")
    nn.train(X, y_one_hot, epochs=1000, batch_size=4, verbose=True)
    
    print("\n\nTesting predictions:")
    for i, x in enumerate(X):
        pred = nn.predict(x)
        probs = nn.calculate_outputs(x)[0]
        print(f"Input: {x} -> Predicted: {pred[0]} (True: {y[i]}) - Probabilities: {probs}")
