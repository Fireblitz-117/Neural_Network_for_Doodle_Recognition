"""Quick test of the model."""
import pickle
from neural_network import NeuralNetwork
import numpy as np

# Load model and categories
nn = NeuralNetwork.load('doodle_model.pkl')
with open('categories.pkl', 'rb') as f:
    categories = pickle.load(f)

print(f"Model output size: {nn.layer_sizes[-1]}")
print(f"Categories: {categories}")
print()

# Load training data
with open('my_training_data.pkl', 'rb') as f:
    data = pickle.load(f)

# Test one from each category
for cat_idx, category in enumerate(categories):
    if category in data and len(data[category]) > 0:
        drawing = data[category][0].flatten().reshape(1, -1)
        activations, _ = nn.forward(drawing)
        predictions = activations[-1][0]

        predicted_idx = np.argmax(predictions)
        confidence = predictions[predicted_idx] * 100

        status = "OK" if predicted_idx == cat_idx else "FAIL"
        print(f"[{status}] {category:10s} -> {categories[predicted_idx]:10s} ({confidence:.1f}%)")
