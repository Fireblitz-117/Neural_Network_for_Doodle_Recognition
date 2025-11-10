"""Quick test to see what the model is actually predicting."""
import pickle
import numpy as np
from neural_network import NeuralNetwork

# Load model and categories
print("Loading model...")
nn = NeuralNetwork.load('doodle_model.pkl')
with open('categories.pkl', 'rb') as f:
    categories = pickle.load(f)

# Load training data
print("Loading training data...")
with open('my_training_data.pkl', 'rb') as f:
    data = pickle.load(f)

print("\n" + "="*60)
print("TESTING MODEL ON YOUR TRAINING DATA")
print("="*60)

# Test a few samples from each category
for cat_idx, (category, drawings) in enumerate(data.items()):
    if len(drawings) == 0:
        continue

    print(f"\n{category.upper()}:")
    print("-" * 40)

    # Test first 3 drawings from this category
    for i in range(min(3, len(drawings))):
        drawing = drawings[i].flatten().reshape(1, -1)
        activations, _ = nn.forward(drawing)
        predictions = activations[-1][0]  # Get output layer, first sample

        # Get top 3 predictions
        top_indices = np.argsort(predictions)[-3:][::-1]

        print(f"  Drawing {i+1}:")
        for idx in top_indices:
            print(f"    {categories[idx]}: {predictions[idx]*100:.1f}%")

print("\n" + "="*60)
print("PREDICTION DISTRIBUTION")
print("="*60)

# Count what the model predicts for all training samples
prediction_counts = {cat: 0 for cat in categories}

for category, drawings in data.items():
    for drawing in drawings:
        prediction = nn.predict(drawing.flatten().reshape(1, -1))[0]
        predicted_category = categories[prediction]
        prediction_counts[predicted_category] += 1

print("\nWhat model predicts across all training samples:")
total = sum(prediction_counts.values())
for cat in categories:
    count = prediction_counts[cat]
    pct = (count / total) * 100 if total > 0 else 0
    print(f"  {cat}: {count}/{total} ({pct:.1f}%)")
