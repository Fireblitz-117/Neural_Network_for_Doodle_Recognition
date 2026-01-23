"""Diagnose why cat and house predict as apple."""
import pickle
import numpy as np
from neural_network import NeuralNetwork

# Load everything
nn = NeuralNetwork.load('doodle_model.pkl')
with open('categories.pkl', 'rb') as f:
    categories = pickle.load(f)
with open('my_training_data.pkl', 'rb') as f:
    data = pickle.load(f)

print("="*70)
print("DIAGNOSING APPLE CONFUSION ISSUE")
print("="*70)

# Test all samples from problematic categories
problem_cats = ['cat', 'house', 'apple']

for category in problem_cats:
    print(f"\n{category.upper()} - Testing all {len(data[category])} samples:")
    print("-" * 70)

    cat_idx = categories.index(category)
    predictions_summary = {cat: 0 for cat in categories}

    for i, drawing in enumerate(data[category]):
        input_data = drawing.flatten().reshape(1, -1)
        activations, _ = nn.forward(input_data)
        predictions = activations[-1][0]

        predicted_idx = np.argmax(predictions)
        predicted_cat = categories[predicted_idx]
        confidence = predictions[predicted_idx] * 100

        predictions_summary[predicted_cat] += 1

        # Show first 5 and any misclassified
        if i < 5 or predicted_idx != cat_idx:
            status = "OK" if predicted_idx == cat_idx else "FAIL"
            print(f"  [{status}] Sample {i+1:2d}: {predicted_cat:10s} ({confidence:.1f}%)")

    print(f"\nSummary for {category}:")
    for cat in categories:
        count = predictions_summary[cat]
        pct = (count / len(data[category])) * 100
        if count > 0:
            print(f"  Predicted as {cat:10s}: {count:2d}/{len(data[category])} ({pct:.0f}%)")

# Check similarity between these categories
print("\n" + "="*70)
print("SIMILARITY ANALYSIS")
print("="*70)

category_averages = {}
for cat in problem_cats:
    drawings = data[cat]
    avg = np.mean([d.flatten() for d in drawings], axis=0)
    category_averages[cat] = avg

for i, cat1 in enumerate(problem_cats):
    for j, cat2 in enumerate(problem_cats):
        if i < j:
            vec1 = category_averages[cat1]
            vec2 = category_averages[cat2]
            similarity = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
            print(f"{cat1:10s} vs {cat2:10s}: {similarity:.3f} similarity")

# Check what the model weights are doing
print("\n" + "="*70)
print("MODEL OUTPUT LAYER ANALYSIS")
print("="*70)

# Get the output layer weights
output_weights = nn.weights[-1]  # Shape: (64, 6)
output_biases = nn.biases[-1]    # Shape: (1, 6)

apple_idx = categories.index('apple')
cat_idx = categories.index('cat')
house_idx = categories.index('house')

print(f"\nApple output bias: {output_biases[0][apple_idx]:.4f}")
print(f"Cat output bias: {output_biases[0][cat_idx]:.4f}")
print(f"House output bias: {output_biases[0][house_idx]:.4f}")

print("\nApple output weights (first 10):", output_weights[:10, apple_idx])
print("Cat output weights (first 10):", output_weights[:10, cat_idx])

# Check if drawings are too sparse
print("\n" + "="*70)
print("DRAWING DENSITY CHECK")
print("="*70)

for cat in problem_cats:
    drawings = data[cat]
    all_pixels = np.array([d.flatten() for d in drawings])
    mean_density = np.mean(all_pixels)
    nonzero_pct = np.mean(all_pixels > 0.01) * 100

    print(f"{cat:10s}: mean={mean_density:.4f}, non-zero={nonzero_pct:.1f}%")
