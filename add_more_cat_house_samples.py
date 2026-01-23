"""
Add more training samples for cat and house by opening the data collector
for only those 2 categories.

This lets you draw more varied examples to improve the model.
"""
import pickle

print("="*70)
print("ADD MORE CAT & HOUSE TRAINING SAMPLES")
print("="*70)

# Load existing data
with open('my_training_data.pkl', 'rb') as f:
    data = pickle.load(f)

print("\nCurrent sample counts:")
for cat, drawings in data.items():
    print(f"  {cat:10s}: {len(drawings)} samples")

print("\n" + "="*70)
print("RECOMMENDATION:")
print("="*70)
print("\nYour cat and house predictions are failing because your live")
print("drawings look different from your training drawings.")
print("\nSOLUTION:")
print("1. Run: python collect_training_data.py")
print("2. Press N until you get to 'cat'")
print("3. Draw 5-10 MORE cat examples in DIFFERENT styles:")
print("   - Some with bodies, some without")
print("   - Some with whiskers, some without")
print("   - Different sizes and positions")
print("4. Press N to get to 'house'")
print("5. Draw 5-10 MORE house examples in DIFFERENT styles:")
print("   - Different roof styles")
print("   - With/without windows")
print("   - Different proportions")
print("6. Press T to retrain")
print("\nThis will make the model more flexible and recognize")
print("your natural drawing style better!")
print("="*70)
