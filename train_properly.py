"""Train the model properly with extensive diagnostics."""
import pickle
import numpy as np
from neural_network import NeuralNetwork, one_hot_encode

# Set random seed for reproducibility
np.random.seed(42)

# Load your drawings
print("Loading training data...")
with open('my_training_data.pkl', 'rb') as f:
    drawings_per_category = pickle.load(f)

CATEGORIES = ['cat', 'house', 'airplane', 'fish', 'car',
              'tree', 'bird', 'flower', 'bicycle', 'apple']

# Prepare data
X = []
y = []

print("\nDataset composition:")
for cat_idx, category in enumerate(CATEGORIES):
    drawings = drawings_per_category[category]
    count = len(drawings)
    print(f"  {category:10s}: {count:3d} samples")
    for drawing in drawings:
        X.append(drawing.flatten())
        y.append(cat_idx)

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)

print(f"\nTotal samples: {len(X)}")
print(f"Input shape: {X.shape}")
print(f"Labels shape: {y.shape}")

# Shuffle with fixed seed
np.random.seed(42)
indices = np.random.permutation(len(X))
X = X[indices]
y = y[indices]

# Split 80/20
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print(f"Training set: {len(X_train)}")
print(f"Test set: {len(X_test)}")

# One-hot encode
y_train_one_hot = one_hot_encode(y_train, len(CATEGORIES))

print("\n" + "="*70)
print("TRAINING NEURAL NETWORK")
print("="*70)

# Create network with specific seed
np.random.seed(42)
nn = NeuralNetwork(
    layer_sizes=[784, 256, 128, len(CATEGORIES)],
    activation='relu',
    learning_rate=0.005  # Lower learning rate for stability
)

print(f"\nArchitecture: 784 -> 256 -> 128 -> 10")
print(f"Learning rate: 0.005")
print(f"Epochs: 150")
print(f"Batch size: 4 (small dataset)")
print(f"Activation: ReLU (hidden), Softmax (output)")
print()

# Train with verbose output
history = nn.train(
    X_train, y_train_one_hot,
    epochs=150,
    batch_size=4,  # Very small batch for tiny dataset
    verbose=True,
    validation_data=(X_test, y_test)
)

print("\n" + "="*70)
print("TRAINING COMPLETE - EVALUATING")
print("="*70)

# Evaluate
train_acc = nn.evaluate(X_train, y_train)
test_acc = nn.evaluate(X_test, y_test)

print(f"\nFinal Training Accuracy: {train_acc:.2f}%")
print(f"Final Test Accuracy: {test_acc:.2f}%")

# Test on actual training samples
print("\n" + "="*70)
print("PREDICTIONS ON FIRST SAMPLE FROM EACH CATEGORY")
print("="*70)

correct = 0
total = 0

for cat_idx, category in enumerate(CATEGORIES):
    if len(drawings_per_category[category]) > 0:
        drawing = drawings_per_category[category][0].flatten().reshape(1, -1)
        activations, _ = nn.forward(drawing)
        predictions = activations[-1][0]

        predicted_idx = np.argmax(predictions)
        confidence = predictions[predicted_idx] * 100
        is_correct = predicted_idx == cat_idx

        status = "[OK]" if is_correct else "[FAIL]"
        print(f"{status} {category:10s} -> {CATEGORIES[predicted_idx]:10s} ({confidence:.1f}%)")

        if is_correct:
            correct += 1
        total += 1

sample_acc = (correct / total) * 100 if total > 0 else 0
print(f"\nSample prediction accuracy: {correct}/{total} ({sample_acc:.1f}%)")

# Save if good
if train_acc > 90 and sample_acc > 70:
    print("\n" + "="*70)
    print("[SUCCESS] Model training successful!")
    print("="*70)
    nn.save('doodle_model.pkl')
    with open('categories.pkl', 'wb') as f:
        pickle.dump(CATEGORIES, f)
    print("\nModel saved to: doodle_model.pkl")
    print("Categories saved to: categories.pkl")
    print("\nYou can now run: python doodle_app.py")
else:
    print("\n" + "="*70)
    print("[WARNING] Training did not meet quality threshold")
    print("="*70)
    print(f"Training accuracy: {train_acc:.1f}% (need >90%)")
    print(f"Sample accuracy: {sample_acc:.1f}% (need >70%)")
    print("\nModel NOT saved. Try:")
    print("  1. Collecting more diverse training data")
    print("  2. Making sure drawings are clear and distinct")
    print("  3. Running this script again")
