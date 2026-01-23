"""Final cleanup - remove apple sample that looks like cat."""
import pickle

# Load current data
with open('my_training_data.pkl', 'rb') as f:
    data = pickle.load(f)

print("="*70)
print("FINAL CLEANUP")
print("="*70)

print("\nCurrent counts:")
for cat, drawings in data.items():
    print(f"  {cat:10s}: {len(drawings)} samples")

# Apple sample #5 (index 4) looks like cat
print("\nRemoving apple sample #5 (looks like cat)")
original_apple_count = len(data['apple'])
data['apple'] = [data['apple'][i] for i in range(len(data['apple'])) if i != 4]

print(f"apple: {original_apple_count} -> {len(data['apple'])} samples")

# Save
with open('my_training_data.pkl', 'wb') as f:
    pickle.dump(data, f)

print("\n[OK] Final cleaned data saved!")

print("\n" + "="*70)
print("FINAL DATASET")
print("="*70)
total = 0
for cat, drawings in data.items():
    print(f"  {cat:10s}: {len(drawings)} samples")
    total += len(drawings)
print(f"\nTotal: {total} samples (removed 4 bad ones from original 121)")

print("\n" + "="*70)
print("RETRAINING NOW...")
print("="*70)
