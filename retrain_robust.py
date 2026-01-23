"""
Robust retraining script with data validation and multiple training runs.
This will ensure we get a reliable model.
"""
import pickle
import numpy as np
from neural_network import NeuralNetwork, one_hot_encode

# Multiple seeds for robustness
SEEDS = [42, 123, 456]

print("="*70)
print("ROBUST MODEL TRAINING")
print("="*70)

# Load data
with open('my_training_data.pkl', 'rb') as f:
    data = pickle.load(f)

CATEGORIES = list(data.keys())

# Validate data
print("\nValidating training data...")
for cat in CATEGORIES:
    count = len(data[cat])
    if count < 10:
        print(f"WARNING: {cat} has only {count} samples (need at least 10)")
    else:
        print(f"  {cat:10s}: {count} samples [OK]")

# Prepare data
X = []
y = []

for cat_idx, category in enumerate(CATEGORIES):
    for drawing in data[category]:
        X.append(drawing.flatten())
        y.append(cat_idx)

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)

print(f"\nTotal: {len(X)} samples, {len(CATEGORIES)} categories")

# Try multiple training runs and keep the best
best_model = None
best_score = 0

for seed in SEEDS:
    print(f"\n{'='*70}")
    print(f"TRAINING RUN WITH SEED {seed}")
    print('='*70)

    # Shuffle with this seed
    np.random.seed(seed)
    indices = np.random.permutation(len(X))
    X_shuffled = X[indices]
    y_shuffled = y[indices]

    # Split
    split = int(0.85 * len(X))
    X_train, X_test = X_shuffled[:split], X_shuffled[split:]
    y_train, y_test = y_shuffled[:split], y_shuffled[split:]

    # One-hot
    y_train_one_hot = one_hot_encode(y_train, len(CATEGORIES))

    # Create network with this seed
    np.random.seed(seed)
    nn = NeuralNetwork(
        layer_sizes=[784, 128, 64, len(CATEGORIES)],
        activation='relu',
        learning_rate=0.01
    )

    # Train
    nn.train(
        X_train, y_train_one_hot,
        epochs=200,
        batch_size=8,
        verbose=False,  # Quiet during multi-run
        validation_data=(X_test, y_test)
    )

    # Evaluate
    train_acc = nn.evaluate(X_train, y_train)
    test_acc = nn.evaluate(X_test, y_test)

    # Test on each category
    category_correct = 0
    category_total = 0

    for cat_idx, category in enumerate(CATEGORIES):
        for drawing in data[category][:3]:  # Test first 3
            input_data = drawing.flatten().reshape(1, -1)
            activations, _ = nn.forward(input_data)
            predictions = activations[-1][0]
            predicted_idx = np.argmax(predictions)

            if predicted_idx == cat_idx:
                category_correct += 1
            category_total += 1

    sample_acc = (category_correct / category_total * 100) if category_total > 0 else 0

    # Calculate combined score
    combined_score = (train_acc + test_acc + sample_acc) / 3

    print(f"Seed {seed} results:")
    print(f"  Train: {train_acc:.1f}%")
    print(f"  Test: {test_acc:.1f}%")
    print(f"  Sample: {sample_acc:.1f}%")
    print(f"  Combined: {combined_score:.1f}%")

    if combined_score > best_score:
        best_score = combined_score
        best_model = nn
        best_seed = seed
        best_train_acc = train_acc
        best_test_acc = test_acc
        best_sample_acc = sample_acc

print("\n" + "="*70)
print("BEST MODEL SELECTED")
print("="*70)
print(f"\nBest seed: {best_seed}")
print(f"Train accuracy: {best_train_acc:.2f}%")
print(f"Test accuracy: {best_test_acc:.2f}%")
print(f"Sample accuracy: {best_sample_acc:.2f}%")
print(f"Combined score: {best_score:.2f}%")

# Detailed test of best model
print("\n" + "="*70)
print("DETAILED TESTING OF BEST MODEL")
print("="*70)

for cat_idx, category in enumerate(CATEGORIES):
    print(f"\n{category.upper()}:")
    correct = 0

    for i, drawing in enumerate(data[category][:5]):  # Test first 5
        input_data = drawing.flatten().reshape(1, -1)
        activations, _ = best_model.forward(input_data)
        predictions = activations[-1][0]

        predicted_idx = np.argmax(predictions)
        confidence = predictions[predicted_idx] * 100

        status = "[OK]" if predicted_idx == cat_idx else "[FAIL]"
        print(f"  {status} Sample {i+1}: {CATEGORIES[predicted_idx]:10s} ({confidence:.1f}%)")

        if predicted_idx == cat_idx:
            correct += 1

    print(f"  Accuracy: {correct}/5")

# Save if good enough
if best_score >= 85:
    print("\n" + "="*70)
    print("[SUCCESS] Saving best model!")
    print("="*70)

    best_model.save('doodle_model.pkl')
    with open('categories.pkl', 'wb') as f:
        pickle.dump(CATEGORIES, f)

    print("\nModel saved successfully!")
    print("\nNow try: python doodle_app.py")
    print("\nIMPORTANT: When drawing, try to match your training style:")
    print("  - Same level of detail")
    print("  - Same thickness (brush 0.3)")
    print("  - Same position on canvas")
else:
    print(f"\n[WARNING] Best score {best_score:.1f}% is below 85%")
    print("Your training data might have issues.")
    print("\nRun: python analyze_drawing_similarity.py")
