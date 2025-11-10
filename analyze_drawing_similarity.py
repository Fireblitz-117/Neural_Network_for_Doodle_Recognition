"""Analyze if your drawings are too similar across categories."""
import pickle
import numpy as np

# Load training data
with open('my_training_data.pkl', 'rb') as f:
    data = pickle.load(f)

CATEGORIES = ['cat', 'house', 'airplane', 'fish', 'car',
              'tree', 'bird', 'flower', 'bicycle', 'apple']

print("="*70)
print("ANALYZING DRAWING DISTINCTIVENESS")
print("="*70)

# Calculate average drawing for each category
category_averages = {}
for cat in CATEGORIES:
    drawings = data[cat]
    if len(drawings) > 0:
        avg = np.mean([d.flatten() for d in drawings], axis=0)
        category_averages[cat] = avg

# Calculate similarity between categories
print("\nSimilarity between categories (lower = more distinct):")
print("(Cosine similarity: 1.0 = identical, 0.0 = completely different)\n")

similarities = []

for i, cat1 in enumerate(CATEGORIES):
    for j, cat2 in enumerate(CATEGORIES):
        if i < j and cat1 in category_averages and cat2 in category_averages:
            vec1 = category_averages[cat1]
            vec2 = category_averages[cat2]

            # Cosine similarity
            similarity = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
            similarities.append((cat1, cat2, similarity))

# Sort by similarity (highest first)
similarities.sort(key=lambda x: x[2], reverse=True)

print("Most similar pairs (PROBLEM if > 0.7):")
for cat1, cat2, sim in similarities[:10]:
    if sim > 0.6:
        status = "[WARNING]" if sim > 0.7 else "[CAUTION]"
        print(f"  {status} {cat1:10s} <-> {cat2:10s}: {sim:.3f}")
    else:
        print(f"  [OK]      {cat1:10s} <-> {cat2:10s}: {sim:.3f}")

print("\n" + "="*70)
print("CATEGORY STATISTICS")
print("="*70)

for cat in CATEGORIES:
    drawings = data[cat]
    if len(drawings) > 0:
        # Calculate variance within category
        all_pixels = np.array([d.flatten() for d in drawings])
        variance = np.var(all_pixels, axis=0).mean()

        # Calculate "spread" - how different are drawings within category
        pairwise_diffs = []
        for i in range(min(5, len(drawings))):
            for j in range(i+1, min(5, len(drawings))):
                diff = np.mean(np.abs(drawings[i] - drawings[j]))
                pairwise_diffs.append(diff)

        avg_internal_diff = np.mean(pairwise_diffs) if pairwise_diffs else 0

        print(f"{cat:10s}: variance={variance:.5f}, internal_diff={avg_internal_diff:.5f}")

print("\n" + "="*70)
print("DIAGNOSIS")
print("="*70)

# Check for issues
high_similarity = [s for s in similarities if s[2] > 0.7]

if high_similarity:
    print("\n[PROBLEM FOUND] Some categories are too similar!")
    print("\nYour drawings for these categories look too alike:")
    for cat1, cat2, sim in high_similarity:
        print(f"  - {cat1} and {cat2} ({sim:.1%} similar)")
    print("\nSUGGESTIONS:")
    print("1. Look at your drawings for these categories")
    print("2. Make them more distinctive:")
    print("   - Use different shapes")
    print("   - Draw in different areas of canvas")
    print("   - Add unique features")
    print("3. Delete and redraw the confused categories")
    print("4. Run: python collect_training_data.py")
else:
    print("\n[OK] Categories are reasonably distinct!")
    print("\nThe problem might be:")
    print("1. Drawings are too simple/sparse")
    print("2. Need more training examples")
    print("3. Drawing style varies too much within each category")
