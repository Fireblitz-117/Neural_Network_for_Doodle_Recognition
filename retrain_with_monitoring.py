"""Retrain with better monitoring to see what's happening."""
import pickle
import numpy as np
from neural_network import NeuralNetwork, one_hot_encode

# Load your drawings
print("Loading your training data...")
with open('my_training_data.pkl', 'rb') as f:
    drawings_per_category = pickle.load(f)

CATEGORIES = ['cat', 'house', 'airplane', 'fish', 'car',
              'tree', 'bird', 'flower', 'bicycle', 'apple']

# Prepare data
X = []
y = []

for cat_idx, category in enumerate(CATEGORIES):
    drawings = drawings_per_category[category]
    print(f"  {category}: {len(drawings)} drawings")
    for drawing in drawings:
        X.append(drawing.flatten())
        y.append(cat_idx)

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)

print(f"\nTotal samples: {len(X)}")

# Shuffle
indices = np.random.permutation(len(X))
X = X[indices]
y = y[indices]

# Split 80/20
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print(f"Training: {len(X_train)}")
print(f"Testing: {len(X_test)}")

# One-hot encode
y_train_one_hot = one_hot_encode(y_train, len(CATEGORIES))

print("\n" + "="*60)
print("TRAINING WITH BETTER PARAMETERS")
print("="*60)

# Create network
nn = NeuralNetwork(
    layer_sizes=[784, 256, 128, len(CATEGORIES)],
    activation='relu',
    learning_rate=0.01  # Try 0.01 first
)

print("\nTraining with:")
print(f"  - Learning rate: 0.01")
print(f"  - Epochs: 100 (increased from 50)")
print(f"  - Batch size: 8 (decreased from 16 for more updates)")
print(f"  - Architecture: 784 -> 256 -> 128 -> 10")
print()

# Train with verbose output
nn.train(
    X_train, y_train_one_hot,
    epochs=100,
    batch_size=8,
    verbose=True,
    validation_data=(X_test, y_test)
)

print("\n" + "="*60)
print("FINAL EVALUATION")
print("="*60)

train_acc = nn.evaluate(X_train, y_train)
test_acc = nn.evaluate(X_test, y_test)

print(f"Training Accuracy: {train_acc:.2f}%")
print(f"Test Accuracy: {test_acc:.2f}%")

# Test a few samples
print("\n" + "="*60)
print("SAMPLE PREDICTIONS")
print("="*60)

for cat_idx, category in enumerate(CATEGORIES):
    if len(drawings_per_category[category]) > 0:
        drawing = drawings_per_category[category][0].flatten().reshape(1, -1)
        activations, _ = nn.forward(drawing)
        predictions = activations[-1][0]

        predicted_idx = np.argmax(predictions)
        confidence = predictions[predicted_idx] * 100

        print(f"{category:10s} -> {CATEGORIES[predicted_idx]:10s} ({confidence:.1f}%)")

# Save if good
if train_acc > 80:
    print("\n[OK] Training successful! Saving model...")
    nn.save('doodle_model.pkl')
    with open('categories.pkl', 'wb') as f:
        pickle.dump(CATEGORIES, f)
    print("[OK] Model saved!")
else:
    print(f"\n[WARNING] Training accuracy only {train_acc:.1f}% - NOT saving.")
    print("  Model would be worse than random guessing!")
