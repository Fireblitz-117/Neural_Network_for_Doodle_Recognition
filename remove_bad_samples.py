"""Remove the specific bad training samples identified."""
import pickle
import numpy as np
from neural_network import NeuralNetwork

# Load data
with open('my_training_data.pkl', 'rb') as f:
    data = pickle.load(f)

print("="*70)
print("REMOVING BAD TRAINING SAMPLES")
print("="*70)

# Backup original
with open('my_training_data_backup.pkl', 'wb') as f:
    pickle.dump(data, f)
print("\nBackup saved to: my_training_data_backup.pkl")

# Remove problematic samples
print("\nRemoving samples:")
print("  - house sample #5 (looks like tree)")
print("  - house sample #12 (looks like apple)")
print("  - bicycle sample #16 (looks like tree)")

# Remove by index (0-based, so sample #5 = index 4, etc.)
original_house_count = len(data['house'])
original_bicycle_count = len(data['bicycle'])

# Remove house samples (indices 4 and 11, which are samples #5 and #12)
data['house'] = [data['house'][i] for i in range(len(data['house'])) if i not in [4, 11]]

# Remove bicycle sample (index 15, which is sample #16)
data['bicycle'] = [data['bicycle'][i] for i in range(len(data['bicycle'])) if i != 15]

print(f"\nhouse: {original_house_count} -> {len(data['house'])} samples")
print(f"bicycle: {original_bicycle_count} -> {len(data['bicycle'])} samples")

# Save cleaned data
with open('my_training_data.pkl', 'wb') as f:
    pickle.dump(data, f)

print("\n[OK] Cleaned data saved!")

print("\n" + "="*70)
print("NEW DATASET")
print("="*70)
total = 0
for cat, drawings in data.items():
    print(f"  {cat:10s}: {len(drawings)} samples")
    total += len(drawings)
print(f"\nTotal: {total} samples")

print("\n" + "="*70)
print("NEXT STEP")
print("="*70)
print("\nNow retrain with cleaned data:")
print("  python retrain_robust.py")
print("\nThis should improve accuracy!")
