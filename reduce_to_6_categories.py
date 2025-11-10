"""
Remove the 4 most problematic categories and keep the 6 best ones.

Based on similarity analysis, we'll remove the most confused categories.
"""
import pickle
import numpy as np
from neural_network import NeuralNetwork, one_hot_encode

np.random.seed(42)

print("="*70)
print("REDUCING TO 6 MOST DISTINCT CATEGORIES")
print("="*70)

# Load original data
with open('my_training_data.pkl', 'rb') as f:
    original_data = pickle.load(f)

ALL_CATEGORIES = ['cat', 'house', 'airplane', 'fish', 'car',
                  'tree', 'bird', 'flower', 'bicycle', 'apple']

# Based on similarity analysis, car is most problematic (similar to everything)
# Also removing: airplane, bird, flower (too similar to other things)
# Keeping: cat, house, fish, tree, bicycle, apple

REMOVE = ['car', 'airplane', 'bird', 'flower']
KEEP = ['cat', 'house', 'fish', 'tree', 'bicycle', 'apple']

print(f"\nRemoving these confused categories: {', '.join(REMOVE)}")
print(f"Keeping these distinct categories: {', '.join(KEEP)}")

# Create new dataset
new_data = {cat: original_data[cat] for cat in KEEP}

# Save new training data
with open('my_training_data.pkl', 'wb') as f:
    pickle.dump(new_data, f)

print("\n[OK] Updated my_training_data.pkl with 6 categories")

# Prepare training data
X = []
y = []

print("\nNew dataset composition:")
for cat_idx, category in enumerate(KEEP):
    drawings = new_data[category]
    count = len(drawings)
    print(f"  {category:10s}: {count:3d} samples")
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

# Split
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print(f"Training set: {len(X_train)}")
print(f"Test set: {len(X_test)}")

# One-hot encode
y_train_one_hot = one_hot_encode(y_train, len(KEEP))

print("\n" + "="*70)
print("TRAINING ON 6 CATEGORIES")
print("="*70)

# Create network (note: output layer now has 6 neurons instead of 10)
nn = NeuralNetwork(
    layer_sizes=[784, 256, 128, len(KEEP)],
    activation='relu',
    learning_rate=0.005
)

print(f"\nArchitecture: 784 -> 256 -> 128 -> {len(KEEP)}")
print(f"Learning rate: 0.005")
print(f"Epochs: 150")
print(f"Batch size: 4")
print()

# Train
nn.train(
    X_train, y_train_one_hot,
    epochs=150,
    batch_size=4,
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

# Test predictions
print("\n" + "="*70)
print("SAMPLE PREDICTIONS")
print("="*70)

correct = 0
total = 0

for cat_idx, category in enumerate(KEEP):
    if len(new_data[category]) > 0:
        drawing = new_data[category][0].flatten().reshape(1, -1)
        activations, _ = nn.forward(drawing)
        predictions = activations[-1][0]

        predicted_idx = np.argmax(predictions)
        confidence = predictions[predicted_idx] * 100
        is_correct = predicted_idx == cat_idx

        status = "[OK]" if is_correct else "[FAIL]"
        print(f"{status} {category:10s} -> {KEEP[predicted_idx]:10s} ({confidence:.1f}%)")

        if is_correct:
            correct += 1
        total += 1

sample_acc = (correct / total) * 100 if total > 0 else 0
print(f"\nSample accuracy: {correct}/{total} ({sample_acc:.1f}%)")

# Check distinctiveness
print("\n" + "="*70)
print("CATEGORY DISTINCTIVENESS (6 categories)")
print("="*70)

category_averages = {}
for cat in KEEP:
    drawings = new_data[cat]
    avg = np.mean([d.flatten() for d in drawings], axis=0)
    category_averages[cat] = avg

similarities = []
for i, cat1 in enumerate(KEEP):
    for j, cat2 in enumerate(KEEP):
        if i < j:
            vec1 = category_averages[cat1]
            vec2 = category_averages[cat2]
            similarity = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
            similarities.append((cat1, cat2, similarity))

similarities.sort(key=lambda x: x[2], reverse=True)

print("\nSimilarity between remaining categories:")
for cat1, cat2, sim in similarities:
    if sim > 0.7:
        status = "[WARN]"
    else:
        status = "[OK]  "
    print(f"  {status} {cat1:10s} <-> {cat2:10s}: {sim:.3f}")

avg_similarity = np.mean([s[2] for s in similarities])
print(f"\nAverage similarity: {avg_similarity:.3f}")

# Save model and categories
if train_acc > 85:
    print("\n" + "="*70)
    print("[SUCCESS] Model trained on 6 categories!")
    print("="*70)

    nn.save('doodle_model.pkl')
    with open('categories.pkl', 'wb') as f:
        pickle.dump(KEEP, f)

    print("\nModel saved to: doodle_model.pkl")
    print("Categories saved to: categories.pkl")
    print(f"\nNew categories: {', '.join(KEEP)}")
    print("\nNow run: python doodle_app.py")
    print("You should see MUCH better accuracy with fewer, more distinct categories!")
else:
    print(f"\n[WARNING] Training accuracy only {train_acc:.1f}%")
    print("Model NOT saved.")
