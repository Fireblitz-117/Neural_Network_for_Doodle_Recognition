"""
Create MUCH BETTER model with hand-drawn style patterns
This simulates actual human drawing styles
"""

import numpy as np
import pickle
from neural_network import NeuralNetwork, one_hot_encode
from scipy import ndimage

CATEGORIES = ['cat', 'house', 'airplane', 'fish', 'car', 
              'tree', 'bird', 'flower', 'bicycle', 'apple']

def add_hand_drawn_effect(img):
    """Add realistic hand-drawn wobble and variation."""
    # Add slight gaussian blur (like hand-drawn lines aren't perfect)
    img = ndimage.gaussian_filter(img, sigma=0.5)
    
    # Add wobble by slightly distorting
    rows, cols = img.shape
    row_indices, col_indices = np.meshgrid(np.arange(rows), np.arange(cols), indexing='ij')
    
    # Add wave distortion
    distortion_x = 2 * np.sin(2 * np.pi * row_indices / 28)
    distortion_y = 2 * np.sin(2 * np.pi * col_indices / 28)
    
    # Apply small distortion
    distorted_row = np.clip(row_indices + distortion_x * 0.3, 0, rows - 1).astype(int)
    distorted_col = np.clip(col_indices + distortion_y * 0.3, 0, cols - 1).astype(int)
    
    distorted_img = img[distorted_row, distorted_col]
    
    return distorted_img

def create_cat():
    """Multiple cat drawing styles."""
    patterns = []
    
    # Style 1: Simple cat face
    for _ in range(100):
        img = np.zeros((28, 28))
        # Face circle
        rr, cc = np.ogrid[:28, :28]
        circle = ((rr - 14)**2 + (cc - 14)**2) < 80
        img[circle] = np.random.uniform(0.6, 0.9)
        # Ears
        ear_left = ((rr - 8)**2 + (cc - 9)**2) < 15
        ear_right = ((rr - 8)**2 + (cc - 19)**2) < 15
        img[ear_left] = np.random.uniform(0.7, 1.0)
        img[ear_right] = np.random.uniform(0.7, 1.0)
        # Eyes
        img[12:14, 10:12] = 0.2
        img[12:14, 16:18] = 0.2
        patterns.append(add_hand_drawn_effect(img))
    
    # Style 2: Side view cat
    for _ in range(100):
        img = np.zeros((28, 28))
        # Body
        img[10:20, 8:20] = np.random.uniform(0.6, 0.8)
        # Head
        img[8:16, 16:22] = np.random.uniform(0.6, 0.8)
        # Tail
        img[12:18, 4:10] = np.random.uniform(0.5, 0.7)
        # Ears
        img[6:10, 18:21] = np.random.uniform(0.7, 0.9)
        patterns.append(add_hand_drawn_effect(img))
    
    return patterns

def create_house():
    """Multiple house styles."""
    patterns = []
    
    for _ in range(200):
        img = np.zeros((28, 28))
        # Base
        base_height = np.random.randint(10, 14)
        img[base_height:26, 6:22] = np.random.uniform(0.6, 0.9)
        
        # Roof - triangle
        roof_height = base_height
        for i in range(roof_height):
            width = int((roof_height - i) * 0.8)
            start = max(0, 14 - width)
            end = min(28, 14 + width)
            img[i, start:end] = np.random.uniform(0.6, 0.9)
        
        # Door
        door_start = np.random.randint(10, 13)
        img[base_height+4:25, door_start:door_start+4] = np.random.uniform(0.2, 0.4)
        
        # Window
        if np.random.random() > 0.3:
            img[base_height+2:base_height+5, 16:19] = np.random.uniform(0.2, 0.4)
        
        patterns.append(add_hand_drawn_effect(img))
    
    return patterns

def create_airplane():
    """Multiple airplane styles."""
    patterns = []
    
    for _ in range(200):
        img = np.zeros((28, 28))
        # Body
        body_y = np.random.randint(12, 16)
        img[body_y:body_y+3, 4:24] = np.random.uniform(0.7, 0.9)
        
        # Wings
        wing_center = np.random.randint(12, 16)
        img[6:22, wing_center:wing_center+4] = np.random.uniform(0.6, 0.8)
        
        # Tail
        img[body_y-3:body_y+5, 20:25] = np.random.uniform(0.6, 0.8)
        
        patterns.append(add_hand_drawn_effect(img))
    
    return patterns

def create_fish():
    """Multiple fish styles."""
    patterns = []
    
    for _ in range(200):
        img = np.zeros((28, 28))
        # Body ellipse
        rr, cc = np.ogrid[:28, :28]
        ellipse = ((rr - 14)**2 / 50 + (cc - 12)**2 / 80) < 1
        img[ellipse] = np.random.uniform(0.6, 0.9)
        
        # Tail triangle
        img[10:18, 20:26] = np.random.uniform(0.6, 0.8)
        for i in range(8):
            img[10+i, 20:26-(i//2)] = np.random.uniform(0.6, 0.8)
        
        # Eye
        img[12:15, 8:11] = np.random.uniform(0.1, 0.3)
        
        patterns.append(add_hand_drawn_effect(img))
    
    return patterns

def create_car():
    """Multiple car styles."""
    patterns = []
    
    for _ in range(200):
        img = np.zeros((28, 28))
        # Body
        img[12:22, 5:23] = np.random.uniform(0.6, 0.9)
        # Top/cabin
        img[8:13, 10:20] = np.random.uniform(0.7, 0.9)
        # Wheels
        rr, cc = np.ogrid[:28, :28]
        wheel1 = ((rr - 21)**2 + (cc - 9)**2) < 12
        wheel2 = ((rr - 21)**2 + (cc - 19)**2) < 12
        img[wheel1] = np.random.uniform(0.8, 1.0)
        img[wheel2] = np.random.uniform(0.8, 1.0)
        
        patterns.append(add_hand_drawn_effect(img))
    
    return patterns

def create_tree():
    """Multiple tree styles."""
    patterns = []
    
    for _ in range(200):
        img = np.zeros((28, 28))
        # Trunk
        trunk_width = np.random.randint(3, 6)
        trunk_start = 14 - trunk_width // 2
        img[16:27, trunk_start:trunk_start+trunk_width] = np.random.uniform(0.6, 0.8)
        
        # Foliage - circle or cloud shape
        rr, cc = np.ogrid[:28, :28]
        foliage_size = np.random.randint(70, 100)
        foliage = ((rr - 10)**2 + (cc - 14)**2) < foliage_size
        img[foliage] = np.random.uniform(0.7, 0.9)
        
        patterns.append(add_hand_drawn_effect(img))
    
    return patterns

def create_bird():
    """Multiple bird styles."""
    patterns = []
    
    for _ in range(200):
        img = np.zeros((28, 28))
        # Body
        img[11:19, 10:18] = np.random.uniform(0.7, 0.9)
        # Wings spread
        img[12:17, 4:10] = np.random.uniform(0.6, 0.8)
        img[12:17, 18:24] = np.random.uniform(0.6, 0.8)
        # Head
        img[9:13, 13:17] = np.random.uniform(0.7, 0.9)
        # Beak
        img[10:12, 17:20] = np.random.uniform(0.5, 0.7)
        
        patterns.append(add_hand_drawn_effect(img))
    
    return patterns

def create_flower():
    """Multiple flower styles."""
    patterns = []
    
    for _ in range(200):
        img = np.zeros((28, 28))
        # Stem
        img[14:26, 13:15] = np.random.uniform(0.6, 0.8)
        
        # Center
        rr, cc = np.ogrid[:28, :28]
        center = ((rr - 11)**2 + (cc - 14)**2) < 10
        img[center] = np.random.uniform(0.8, 1.0)
        
        # Petals (5-6 petals around center)
        num_petals = np.random.randint(5, 7)
        for angle in np.linspace(0, 2*np.pi, num_petals, endpoint=False):
            petal_r = int(11 + 6 * np.sin(angle))
            petal_c = int(14 + 6 * np.cos(angle))
            petal = ((rr - petal_r)**2 + (cc - petal_c)**2) < 8
            img[petal] = np.random.uniform(0.7, 0.9)
        
        patterns.append(add_hand_drawn_effect(img))
    
    return patterns

def create_bicycle():
    """Multiple bicycle styles."""
    patterns = []
    
    for _ in range(200):
        img = np.zeros((28, 28))
        # Frame lines
        img[10:12, 8:20] = np.random.uniform(0.6, 0.8)
        img[12:20, 13:15] = np.random.uniform(0.6, 0.8)
        
        # Wheels
        rr, cc = np.ogrid[:28, :28]
        wheel1 = ((rr - 20)**2 + (cc - 9)**2) < 20
        wheel2 = ((rr - 20)**2 + (cc - 19)**2) < 20
        # Just draw circle outline
        wheel1_inner = ((rr - 20)**2 + (cc - 9)**2) < 12
        wheel2_inner = ((rr - 20)**2 + (cc - 19)**2) < 12
        img[wheel1 & ~wheel1_inner] = np.random.uniform(0.7, 0.9)
        img[wheel2 & ~wheel2_inner] = np.random.uniform(0.7, 0.9)
        
        patterns.append(add_hand_drawn_effect(img))
    
    return patterns

def create_apple():
    """Multiple apple styles."""
    patterns = []
    
    for _ in range(200):
        img = np.zeros((28, 28))
        # Apple body - circle
        rr, cc = np.ogrid[:28, :28]
        apple = ((rr - 16)**2 + (cc - 14)**2) < 70
        img[apple] = np.random.uniform(0.6, 0.9)
        
        # Top indent
        indent = ((rr - 10)**2 + (cc - 14)**2) < 10
        img[indent] = np.random.uniform(0.2, 0.4)
        
        # Stem
        img[6:11, 13:15] = np.random.uniform(0.5, 0.7)
        
        patterns.append(add_hand_drawn_effect(img))
    
    return patterns

print("="*60)
print("CREATING ULTRA-REALISTIC TRAINING DATA")
print("="*60)
print("\nThis will take a few moments...")
print("Generating hand-drawn style patterns with variations...")

try:
    from scipy import ndimage
except ImportError:
    print("\nInstalling scipy for better patterns...")
    import subprocess
    subprocess.run(['pip', 'install', '--break-system-packages', 'scipy'], check=True)
    from scipy import ndimage

# Create all patterns
print("\nGenerating patterns:")
all_patterns = []
all_labels = []

pattern_functions = [
    ("cat", create_cat),
    ("house", create_house),
    ("airplane", create_airplane),
    ("fish", create_fish),
    ("car", create_car),
    ("tree", create_tree),
    ("bird", create_bird),
    ("flower", create_flower),
    ("bicycle", create_bicycle),
    ("apple", create_apple)
]

for idx, (name, func) in enumerate(pattern_functions):
    print(f"  Creating {name}...")
    patterns = func()
    all_patterns.extend(patterns)
    all_labels.extend([idx] * len(patterns))

# Convert to numpy
X = np.array([p.flatten() for p in all_patterns], dtype=np.float32)
y = np.array(all_labels, dtype=np.int32)

# Shuffle
indices = np.random.permutation(len(X))
X = X[indices]
y = y[indices]

# Split
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print(f"\n✓ Dataset created!")
print(f"  Total samples: {len(X):,}")
print(f"  Training: {len(X_train):,}")
print(f"  Testing: {len(X_test):,}")

# Train
print("\n" + "="*60)
print("TRAINING ULTRA-REALISTIC MODEL")
print("="*60)

y_train_one_hot = one_hot_encode(y_train, len(CATEGORIES))

print("\nCreating deep neural network...")
nn = NeuralNetwork(
    layer_sizes=[784, 384, 256, 128, len(CATEGORIES)],  # Deeper network!
    activation='relu',
    learning_rate=0.005  # Lower learning rate for stability
)

print("\nTraining for 100 epochs (this will take ~5 minutes)...")
print("-"*60)

nn.train(
    X_train,
    y_train_one_hot,
    epochs=100,
    batch_size=32,
    verbose=True,
    validation_data=(X_test, y_test)
)

# Evaluate
print("\n" + "="*60)
print("FINAL RESULTS")
print("="*60)

train_acc = nn.evaluate(X_train, y_train)
test_acc = nn.evaluate(X_test, y_test)

print(f"\nTraining Accuracy: {train_acc:.2f}%")
print(f"Test Accuracy: {test_acc:.2f}%")

print("\nPer-class accuracy:")
for i, cat in enumerate(CATEGORIES):
    mask = y_test == i
    if np.sum(mask) > 0:
        acc = nn.evaluate(X_test[mask], y_test[mask])
        count = np.sum(mask)
        print(f"  {cat:12s}: {acc:5.1f}% ({count:3d} samples)")

# Save
print("\n" + "="*60)
print("SAVING ULTRA-REALISTIC MODEL")
print("="*60)

nn.save('doodle_model.pkl')
with open('categories.pkl', 'wb') as f:
    pickle.dump(CATEGORIES, f)

print("\n✓ Ultra-realistic model saved!")
print("\n" + "="*60)
print("TRY IT NOW!")
print("="*60)
print("\nRun: python doodle_app.py")
print("\nThis model should work MUCH better!")
print("Try drawing simple, clear shapes.")
print("\nHave fun! 🎨🚀")
