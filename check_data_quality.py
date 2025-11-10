"""Check if training data looks reasonable."""
import pickle
import numpy as np

# Load training data
with open('my_training_data.pkl', 'rb') as f:
    data = pickle.load(f)

CATEGORIES = ['cat', 'house', 'airplane', 'fish', 'car',
              'tree', 'bird', 'flower', 'bicycle', 'apple']

print("="*60)
print("TRAINING DATA STATISTICS")
print("="*60)

for category in CATEGORIES:
    drawings = data[category]
    if len(drawings) > 0:
        # Get statistics
        all_pixels = np.array([d.flatten() for d in drawings])
        mean_val = np.mean(all_pixels)
        std_val = np.std(all_pixels)
        max_val = np.max(all_pixels)
        min_val = np.min(all_pixels)
        nonzero_pct = np.mean(all_pixels > 0.01) * 100

        # Check if drawings are all the same (copy-paste issue)
        unique_drawings = len(np.unique(all_pixels.round(2), axis=0))

        print(f"\n{category.upper()}:")
        print(f"  Count: {len(drawings)}")
        print(f"  Mean pixel value: {mean_val:.4f}")
        print(f"  Std dev: {std_val:.4f}")
        print(f"  Range: [{min_val:.3f}, {max_val:.3f}]")
        print(f"  Non-zero pixels: {nonzero_pct:.1f}%")
        print(f"  Unique patterns: {unique_drawings}/{len(drawings)}")

        # Show ASCII representation of first drawing
        img = drawings[0]
        print(f"  First drawing (28x28):")
        # Show a smaller view
        for y in range(0, 28, 4):
            row = "    "
            for x in range(0, 28, 2):
                val = img[y, x]
                if val > 0.7:
                    row += "##"
                elif val > 0.4:
                    row += "++"
                elif val > 0.1:
                    row += ".."
                else:
                    row += "  "
            print(row)

print("\n" + "="*60)
print("POTENTIAL ISSUES")
print("="*60)

# Check for issues
issues = []

for category in CATEGORIES:
    drawings = data[category]
    if len(drawings) == 0:
        issues.append(f"No drawings for {category}")
    elif len(drawings) < 10:
        issues.append(f"Only {len(drawings)} drawings for {category} (need more)")

    if len(drawings) > 0:
        # Check if all drawings are identical
        all_pixels = np.array([d.flatten() for d in drawings])
        unique = np.unique(all_pixels, axis=0)
        if len(unique) == 1:
            issues.append(f"All {category} drawings are identical!")

        # Check if drawings are too sparse or too dense
        mean_val = np.mean(all_pixels)
        if mean_val < 0.01:
            issues.append(f"{category} drawings are too light/sparse")
        elif mean_val > 0.8:
            issues.append(f"{category} drawings are too dark/dense")

if issues:
    for issue in issues:
        print(f"  - {issue}")
else:
    print("  No obvious issues detected!")
