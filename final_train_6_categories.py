"""Final training on 6 categories with very careful parameters."""
import pickle
import numpy as np
from neural_network import NeuralNetwork, one_hot_encode

# Fixed seed for reproducibility
np.random.seed(123)

print("="*70)
print("FINAL TRAINING: 6 DISTINCT CATEGORIES")
print("="*70)

# Load data
with open('my_training_data.pkl', 'rb') as f:
    data = pickle.load(f)

CATEGORIES = list(data.keys())
print(f"\nCategories: {CATEGORIES}")

# Prepare data
X = []
y = []

for cat_idx, category in enumerate(CATEGORIES):
    drawings = data[category]
    print(f"{category:10s}: {len(drawings)} samples")
    for drawing in drawings:
        X.append(drawing.flatten())
        y.append(cat_idx)

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)

print(f"\nTotal: {len(X)} samples, {len(CATEGORIES)} categories")

# Shuffle
np.random.seed(123)
indices = np.random.permutation(len(X))
X = X[indices]
y = y[indices]

# Split
split = int(0.85 * len(X))  # Use more for training since dataset is small
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print(f"Training: {len(X_train)}, Test: {len(X_test)}")

# One-hot
y_train_one_hot = one_hot_encode(y_train, len(CATEGORIES))

print("\n" + "="*70)
print("TRAINING")
print("="*70)

# Create fresh network
np.random.seed(123)
nn = NeuralNetwork(
    layer_sizes=[784, 128, 64, len(CATEGORIES)],  # Smaller network for small dataset
    activation='relu',
    learning_rate=0.01  # Slightly higher learning rate
)

print(f"\nArchitecture: 784 -> 128 -> 64 -> {len(CATEGORIES)}")
print(f"Learning rate: 0.01")
print(f"Epochs: 200")
print(f"Batch size: 8")
print()

# Train
nn.train(
    X_train, y_train_one_hot,
    epochs=200,
    batch_size=8,
    verbose=True,
    validation_data=(X_test, y_test)
)

print("\n" + "="*70)
print("EVALUATION")
print("="*70)

train_acc = nn.evaluate(X_train, y_train)
test_acc = nn.evaluate(X_test, y_test)

print(f"\nTrain Accuracy: {train_acc:.2f}%")
print(f"Test Accuracy: {test_acc:.2f}%")

# Test on each category
print("\n" + "="*70)
print("PER-CATEGORY PREDICTIONS")
print("="*70)

category_correct = {cat: 0 for cat in CATEGORIES}
category_total = {cat: 0 for cat in CATEGORIES}

for cat_idx, category in enumerate(CATEGORIES):
    drawings = data[category]
    print(f"\n{category.upper()}:")

    for i, drawing in enumerate(drawings[:3]):  # Test first 3
        input_data = drawing.flatten().reshape(1, -1)
        activations, _ = nn.forward(input_data)
        predictions = activations[-1][0]

        predicted_idx = np.argmax(predictions)
        confidence = predictions[predicted_idx] * 100

        status = "[OK]" if predicted_idx == cat_idx else "[FAIL]"
        print(f"  {status} Drawing {i+1}: {CATEGORIES[predicted_idx]:10s} ({confidence:.1f}%)")

        category_total[category] += 1
        if predicted_idx == cat_idx:
            category_correct[category] += 1

print("\n" + "="*70)
print("CATEGORY ACCURACY")
print("="*70)

total_correct = 0
total_tested = 0

for cat in CATEGORIES:
    correct = category_correct[cat]
    total = category_total[cat]
    acc = (correct / total * 100) if total > 0 else 0
    print(f"{cat:10s}: {correct}/{total} ({acc:.0f}%)")
    total_correct += correct
    total_tested += total

overall_sample_acc = (total_correct / total_tested * 100) if total_tested > 0 else 0
print(f"\nOverall: {total_correct}/{total_tested} ({overall_sample_acc:.1f}%)")

# Save if good
if overall_sample_acc >= 70:
    print("\n" + "="*70)
    print("[SUCCESS] Saving model!")
    print("="*70)
    nn.save('doodle_model.pkl')
    with open('categories.pkl', 'wb') as f:
        pickle.dump(CATEGORIES, f)
    print("\nModel saved!")
    print("Run: python doodle_app.py")
else:
    print(f"\n[FAIL] Sample accuracy only {overall_sample_acc:.1f}%")
    print("Model NOT saved - it's not learning properly")
    print("\nYour drawings might be too similar. Run:")
    print("  python analyze_drawing_similarity.py")
