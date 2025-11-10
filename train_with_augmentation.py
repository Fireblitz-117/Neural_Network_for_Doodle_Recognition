"""
Train with DATA AUGMENTATION to improve generalization.

The problem: 20 drawings per category = model memorizes specific drawings
The solution: Generate variations of each drawing = model learns general patterns

We'll create 10x more training data by:
- Shifting drawings left/right/up/down
- Rotating slightly
- Adding noise
- Scaling slightly
"""
import pickle
import numpy as np
from neural_network import NeuralNetwork, one_hot_encode
from scipy.ndimage import shift, rotate as scipy_rotate

np.random.seed(42)

print("="*70)
print("TRAINING WITH DATA AUGMENTATION")
print("="*70)
print("\nThis will create variations of your drawings to help the model")
print("generalize better (recognize similar but not identical drawings)")
print()

# Load your drawings
with open('my_training_data.pkl', 'rb') as f:
    drawings_per_category = pickle.load(f)

CATEGORIES = ['cat', 'house', 'airplane', 'fish', 'car',
              'tree', 'bird', 'flower', 'bicycle', 'apple']

def augment_image(img):
    """Create variations of an image."""
    augmented = []

    # Original
    augmented.append(img.copy())

    # Shifts (small movements)
    for shift_x, shift_y in [(2, 0), (-2, 0), (0, 2), (0, -2), (1, 1), (-1, -1)]:
        shifted = shift(img, (shift_y, shift_x), mode='constant', cval=0)
        augmented.append(shifted)

    # Rotations (small angles)
    for angle in [-5, 5, -10, 10]:
        rotated = scipy_rotate(img, angle, reshape=False, mode='constant', cval=0)
        augmented.append(rotated)

    # Add slight noise
    for _ in range(3):
        noisy = img.copy()
        noise = np.random.normal(0, 0.02, img.shape)
        noisy = np.clip(noisy + noise, 0, 1)
        augmented.append(noisy)

    return augmented

# Prepare augmented data
print("Augmenting training data...")
X = []
y = []

original_count = 0
augmented_count = 0

for cat_idx, category in enumerate(CATEGORIES):
    drawings = drawings_per_category[category]
    print(f"  {category:10s}: {len(drawings):3d} original", end="")

    for drawing in drawings:
        original_count += 1
        # Generate augmented versions
        augmented_drawings = augment_image(drawing)

        for aug_drawing in augmented_drawings:
            X.append(aug_drawing.flatten())
            y.append(cat_idx)
            augmented_count += 1

    print(f" -> {augmented_count - (original_count - len(drawings)):4d} total")

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)

print(f"\nTotal samples: {len(X)} (from {original_count} original)")
print(f"Augmentation factor: ~{len(X) // original_count}x")

# Shuffle
indices = np.random.permutation(len(X))
X = X[indices]
y = y[indices]

# Split
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print(f"\nTraining set: {len(X_train)}")
print(f"Test set: {len(X_test)}")

# One-hot encode
y_train_one_hot = one_hot_encode(y_train, len(CATEGORIES))

print("\n" + "="*70)
print("TRAINING NEURAL NETWORK ON AUGMENTED DATA")
print("="*70)

# Create network
nn = NeuralNetwork(
    layer_sizes=[784, 256, 128, len(CATEGORIES)],
    activation='relu',
    learning_rate=0.01
)

print(f"\nArchitecture: 784 -> 256 -> 128 -> 10")
print(f"Learning rate: 0.01")
print(f"Epochs: 100")
print(f"Batch size: 32 (larger now that we have more data)")
print()

# Train
nn.train(
    X_train, y_train_one_hot,
    epochs=100,
    batch_size=32,
    verbose=True,
    validation_data=(X_test, y_test)
)

print("\n" + "="*70)
print("EVALUATION")
print("="*70)

train_acc = nn.evaluate(X_train, y_train)
test_acc = nn.evaluate(X_test, y_test)

print(f"\nTraining Accuracy: {train_acc:.2f}%")
print(f"Test Accuracy: {test_acc:.2f}%")

# Test on ORIGINAL (non-augmented) drawings
print("\n" + "="*70)
print("TESTING ON ORIGINAL DRAWINGS")
print("="*70)

correct = 0
total = 0

for cat_idx, category in enumerate(CATEGORIES):
    if len(drawings_per_category[category]) > 0:
        # Test first original drawing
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
print(f"\nOriginal drawing accuracy: {correct}/{total} ({sample_acc:.1f}%)")

# Save
if test_acc > 70:
    print("\n" + "="*70)
    print("[SUCCESS] Model with augmentation trained!")
    print("="*70)
    nn.save('doodle_model.pkl')
    with open('categories.pkl', 'wb') as f:
        pickle.dump(CATEGORIES, f)
    print("\nModel saved to: doodle_model.pkl")
    print("\nThe model should now generalize much better!")
    print("It learned from variations of your drawings, not just exact copies.")
    print("\nTry: python doodle_app.py")
else:
    print(f"\n[WARNING] Test accuracy only {test_acc:.1f}%")
    print("Model NOT saved.")
