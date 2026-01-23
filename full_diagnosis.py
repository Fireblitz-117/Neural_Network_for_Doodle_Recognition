"""Complete diagnosis of all categories."""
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
print("COMPLETE DIAGNOSIS - ALL SAMPLES")
print("="*70)

# Create confusion matrix
confusion = {cat: {pred: 0 for pred in categories} for cat in categories}

# Test ALL samples from ALL categories
for true_cat in categories:
    print(f"\n{true_cat.upper()} - Testing all {len(data[true_cat])} samples:")
    print("-" * 70)

    true_idx = categories.index(true_cat)

    for i, drawing in enumerate(data[true_cat]):
        input_data = drawing.flatten().reshape(1, -1)
        activations, _ = nn.forward(input_data)
        predictions = activations[-1][0]

        predicted_idx = np.argmax(predictions)
        predicted_cat = categories[predicted_idx]
        confidence = predictions[predicted_idx] * 100

        # Add to confusion matrix
        confusion[true_cat][predicted_cat] += 1

        # Print misclassifications and low confidence
        if predicted_idx != true_idx or confidence < 70:
            status = "FAIL" if predicted_idx != true_idx else "WARN"
            print(f"  [{status}] Sample {i+1:2d}: predicted as {predicted_cat:10s} ({confidence:.1f}%)")

# Print confusion matrix
print("\n" + "="*70)
print("CONFUSION MATRIX")
print("="*70)
print("\nRows = True category, Columns = Predicted category")
print("High numbers on diagonal = good, off-diagonal = confusion\n")

# Header
print(f"{'TRUE\\PRED':12s}", end="")
for cat in categories:
    print(f"{cat:8s}", end="")
print()
print("-" * 70)

# Matrix
for true_cat in categories:
    print(f"{true_cat:12s}", end="")
    total = len(data[true_cat])
    for pred_cat in categories:
        count = confusion[true_cat][pred_cat]
        if count > 0:
            pct = int((count / total) * 100)
            if true_cat == pred_cat:
                print(f"{count:3d}({pct:2d}%)", end=" ")
            else:
                print(f"*{count:2d}*   ", end=" ")  # Highlight errors
        else:
            print(f"   -    ", end=" ")
    print()

# Analyze which category is most problematic
print("\n" + "="*70)
print("PROBLEM ANALYSIS")
print("="*70)

category_accuracy = {}
for true_cat in categories:
    correct = confusion[true_cat][true_cat]
    total = len(data[true_cat])
    accuracy = (correct / total) * 100
    category_accuracy[true_cat] = accuracy

    status = "OK" if accuracy >= 90 else "PROBLEM"
    print(f"[{status}] {true_cat:10s}: {correct:2d}/{total:2d} correct ({accuracy:.0f}%)")

# Find most confused pairs
print("\n" + "="*70)
print("MOST CONFUSED PAIRS")
print("="*70)

confusions = []
for true_cat in categories:
    for pred_cat in categories:
        if true_cat != pred_cat and confusion[true_cat][pred_cat] > 0:
            count = confusion[true_cat][pred_cat]
            total = len(data[true_cat])
            pct = (count / total) * 100
            confusions.append((true_cat, pred_cat, count, total, pct))

confusions.sort(key=lambda x: x[4], reverse=True)

for true_cat, pred_cat, count, total, pct in confusions[:10]:
    print(f"{true_cat:10s} -> {pred_cat:10s}: {count}/{total} ({pct:.0f}%)")

# Recommendation
print("\n" + "="*70)
print("RECOMMENDATION")
print("="*70)

worst_category = min(category_accuracy.items(), key=lambda x: x[1])
print(f"\nWorst performing category: {worst_category[0]} ({worst_category[1]:.0f}%)")

# Check if removing one category would help
if worst_category[1] < 70:
    print(f"\n[OPTION 1] Remove {worst_category[0]} category")
    print(f"  - This category is causing confusion")
    print(f"  - Removing it would leave 5 strong categories")

print(f"\n[OPTION 2] Fix the problematic drawings")
print(f"  - Delete bad samples from {worst_category[0]}")
print(f"  - Redraw them to be more distinctive")
print(f"  - Run: python collect_training_data.py")

# Check similarity
print("\n" + "="*70)
print("CATEGORY SIMILARITY")
print("="*70)

category_averages = {}
for cat in categories:
    drawings = data[cat]
    avg = np.mean([d.flatten() for d in drawings], axis=0)
    category_averages[cat] = avg

similarities = []
for i, cat1 in enumerate(categories):
    for j, cat2 in enumerate(categories):
        if i < j:
            vec1 = category_averages[cat1]
            vec2 = category_averages[cat2]
            similarity = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
            similarities.append((cat1, cat2, similarity))

similarities.sort(key=lambda x: x[2], reverse=True)

print("\nMost similar pairs (higher = more confusion risk):")
for cat1, cat2, sim in similarities[:5]:
    status = "WARNING" if sim > 0.7 else "OK"
    print(f"[{status}] {cat1:10s} <-> {cat2:10s}: {sim:.3f}")
