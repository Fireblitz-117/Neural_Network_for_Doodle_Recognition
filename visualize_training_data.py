"""Visualize what the training data actually looks like."""
import pickle
import numpy as np
import matplotlib.pyplot as plt

# Load training data
with open('my_training_data.pkl', 'rb') as f:
    data = pickle.load(f)

CATEGORIES = ['cat', 'house', 'airplane', 'fish', 'car',
              'tree', 'bird', 'flower', 'bicycle', 'apple']

# Check basic statistics
print("="*60)
print("TRAINING DATA ANALYSIS")
print("="*60)

for category in CATEGORIES:
    drawings = data[category]
    if len(drawings) > 0:
        # Get statistics
        all_pixels = np.array([d.flatten() for d in drawings])
        mean_val = np.mean(all_pixels)
        max_val = np.max(all_pixels)
        min_val = np.min(all_pixels)
        nonzero = np.mean(all_pixels > 0) * 100

        print(f"{category:10s}: {len(drawings):3d} drawings | "
              f"mean={mean_val:.3f} max={max_val:.3f} min={min_val:.3f} | "
              f"{nonzero:.1f}% pixels used")

# Visualize first drawing from each category
fig, axes = plt.subplots(2, 5, figsize=(15, 6))
axes = axes.flatten()

for idx, category in enumerate(CATEGORIES):
    drawings = data[category]
    if len(drawings) > 0:
        img = drawings[0]
        axes[idx].imshow(img, cmap='gray', vmin=0, vmax=1)
        axes[idx].set_title(f"{category}\n({len(drawings)} samples)")
        axes[idx].axis('off')

plt.tight_layout()
plt.savefig('training_data_visualization.png', dpi=150, bbox_inches='tight')
print("\nVisualization saved to: training_data_visualization.png")
print("Please open this image to see what your drawings look like!")
