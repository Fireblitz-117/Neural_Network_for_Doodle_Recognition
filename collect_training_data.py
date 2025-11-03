"""
DRAW YOUR OWN TRAINING DATA!

This app lets YOU draw examples, then trains the model on YOUR drawings!
This is the BEST way to get high accuracy - train on your own drawing style!
"""

import pygame
import numpy as np
import pickle
from pathlib import Path
from neural_network import NeuralNetwork, one_hot_encode

# Config
CANVAS_SIZE = 560
PANEL_WIDTH = 400
WINDOW_WIDTH = CANVAS_SIZE + PANEL_WIDTH
WINDOW_HEIGHT = CANVAS_SIZE
GRID_SIZE = 28
PIXEL_SIZE = CANVAS_SIZE // GRID_SIZE

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (200, 200, 200)
LIGHT_GRAY = (240, 240, 240)
BLUE = (66, 135, 245)
GREEN = (46, 204, 113)

# Your categories
CATEGORIES = ['cat', 'house', 'airplane', 'fish', 'car', 
              'tree', 'bird', 'flower', 'bicycle', 'apple']

class DataCollector:
    """Collect training data by drawing."""
    
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Draw Training Data - Collect Your Own Drawings!")
        
        self.canvas = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
        self.drawing = False
        self.brush_size = 0.8
        
        self.current_category = 0
        self.drawings_per_category = {}
        for cat in CATEGORIES:
            self.drawings_per_category[cat] = []
        
        self.target_per_category = 20  # Draw 20 examples of each
        
        self.font_large = pygame.font.Font(None, 48)
        self.font_medium = pygame.font.Font(None, 32)
        self.font_small = pygame.font.Font(None, 24)
        
        self.clock = pygame.time.Clock()
        self.running = True
        
        self.load_existing_data()
        
        print("="*60)
        print("TRAINING DATA COLLECTOR")
        print("="*60)
        print("\nDraw examples for each category!")
        print(f"Target: {self.target_per_category} drawings per category")
        print("\nControls:")
        print("  • Draw with mouse")
        print("  • SPACE - Save drawing")
        print("  • C - Clear canvas")
        print("  • N - Next category")
        print("  • T - Train model")
        print("  • Q - Quit")
        print("="*60)
    
    def load_existing_data(self):
        """Load any existing training data."""
        data_file = Path('my_training_data.pkl')
        if data_file.exists():
            with open(data_file, 'rb') as f:
                self.drawings_per_category = pickle.load(f)
            print(f"\nLoaded existing data:")
            for cat, drawings in self.drawings_per_category.items():
                print(f"  {cat}: {len(drawings)} drawings")
    
    def save_data(self):
        """Save collected drawings."""
        with open('my_training_data.pkl', 'wb') as f:
            pickle.dump(self.drawings_per_category, f)
        print("\n✓ Training data saved!")
    
    def save_drawing(self):
        """Save current drawing to dataset."""
        if np.sum(self.canvas) > 0:  # Only if something drawn
            category = CATEGORIES[self.current_category]
            self.drawings_per_category[category].append(self.canvas.copy())
            print(f"✓ Saved {category} #{len(self.drawings_per_category[category])}")
            self.clear_canvas()
            self.save_data()
    
    def clear_canvas(self):
        """Clear the canvas."""
        self.canvas = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    
    def draw_pixel(self, x, y):
        """Draw on canvas."""
        grid_x = x // PIXEL_SIZE
        grid_y = y // PIXEL_SIZE
        
        for dy in range(-int(self.brush_size), int(self.brush_size) + 1):
            for dx in range(-int(self.brush_size), int(self.brush_size) + 1):
                gx = grid_x + dx
                gy = grid_y + dy
                
                if 0 <= gx < GRID_SIZE and 0 <= gy < GRID_SIZE:
                    dist = np.sqrt(dx**2 + dy**2)
                    if dist <= self.brush_size:
                        intensity = 1.0 - (dist / (self.brush_size + 0.5))
                        self.canvas[gy, gx] = min(1.0, self.canvas[gy, gx] + intensity)
    
    def render_canvas(self):
        """Render the canvas."""
        canvas_rect = pygame.Rect(0, 0, CANVAS_SIZE, CANVAS_SIZE)
        pygame.draw.rect(self.screen, WHITE, canvas_rect)
        
        # Draw grid
        for i in range(GRID_SIZE + 1):
            pos = i * PIXEL_SIZE
            pygame.draw.line(self.screen, LIGHT_GRAY, (pos, 0), (pos, CANVAS_SIZE), 1)
            pygame.draw.line(self.screen, LIGHT_GRAY, (0, pos), (CANVAS_SIZE, pos), 1)
        
        # Draw pixels
        for y in range(GRID_SIZE):
            for x in range(GRID_SIZE):
                if self.canvas[y, x] > 0:
                    intensity = int(self.canvas[y, x] * 255)
                    rect = pygame.Rect(x * PIXEL_SIZE + 1, y * PIXEL_SIZE + 1,
                                     PIXEL_SIZE - 1, PIXEL_SIZE - 1)
                    temp_surf = pygame.Surface((PIXEL_SIZE - 1, PIXEL_SIZE - 1))
                    temp_surf.fill(BLACK)
                    temp_surf.set_alpha(intensity)
                    self.screen.blit(temp_surf, rect)
        
        pygame.draw.rect(self.screen, GRAY, canvas_rect, 3)
    
    def render_panel(self):
        """Render the info panel."""
        panel_x = CANVAS_SIZE
        panel_rect = pygame.Rect(panel_x, 0, PANEL_WIDTH, WINDOW_HEIGHT)
        pygame.draw.rect(self.screen, LIGHT_GRAY, panel_rect)
        
        y_offset = 20
        
        # Current category
        category = CATEGORIES[self.current_category]
        cat_text = self.font_large.render(category.upper(), True, BLUE)
        cat_rect = cat_text.get_rect(centerx=panel_x + PANEL_WIDTH // 2, top=y_offset)
        self.screen.blit(cat_text, cat_rect)
        y_offset += 60
        
        # Progress
        count = len(self.drawings_per_category[category])
        progress_text = self.font_medium.render(
            f"{count}/{self.target_per_category} drawings", True, BLACK
        )
        progress_rect = progress_text.get_rect(centerx=panel_x + PANEL_WIDTH // 2, top=y_offset)
        self.screen.blit(progress_text, progress_rect)
        y_offset += 40
        
        # Progress bar
        bar_width = 300
        bar_height = 30
        bar_x = panel_x + (PANEL_WIDTH - bar_width) // 2
        bar_y = y_offset
        
        pygame.draw.rect(self.screen, WHITE, (bar_x, bar_y, bar_width, bar_height))
        pygame.draw.rect(self.screen, GRAY, (bar_x, bar_y, bar_width, bar_height), 2)
        
        fill_width = int((count / self.target_per_category) * bar_width)
        color = GREEN if count >= self.target_per_category else BLUE
        pygame.draw.rect(self.screen, color, (bar_x, bar_y, fill_width, bar_height))
        
        y_offset += 60
        
        # Instructions
        instructions = [
            "Draw the shape!",
            "",
            "When done:",
            "  Press SPACE to save",
            "  Press C to clear",
            "",
            "Press N for next category",
            "",
            "When all collected:",
            "  Press T to train!",
        ]
        
        for line in instructions:
            text = self.font_small.render(line, True, BLACK)
            self.screen.blit(text, (panel_x + 20, y_offset))
            y_offset += 30
        
        # All categories progress
        y_offset += 20
        total_text = self.font_medium.render("All Categories:", True, BLACK)
        self.screen.blit(total_text, (panel_x + 20, y_offset))
        y_offset += 35
        
        for cat in CATEGORIES:
            count = len(self.drawings_per_category[cat])
            color = GREEN if count >= self.target_per_category else BLACK
            text = self.font_small.render(f"{cat}: {count}/{self.target_per_category}", True, color)
            self.screen.blit(text, (panel_x + 30, y_offset))
            y_offset += 25
    
    def can_train(self):
        """Check if we have enough data to train."""
        return all(len(drawings) >= 5 for drawings in self.drawings_per_category.values())
    
    def train_model(self):
        """Train model on collected drawings."""
        if not self.can_train():
            print("\n❌ Need at least 5 drawings per category to train!")
            return
        
        print("\n" + "="*60)
        print("TRAINING ON YOUR DRAWINGS!")
        print("="*60)
        
        # Prepare data
        X = []
        y = []
        
        for cat_idx, (category, drawings) in enumerate(self.drawings_per_category.items()):
            print(f"  {category}: {len(drawings)} drawings")
            for drawing in drawings:
                X.append(drawing.flatten())
                y.append(cat_idx)
        
        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.int32)
        
        # Shuffle
        indices = np.random.permutation(len(X))
        X = X[indices]
        y = y[indices]
        
        # Split
        split = int(0.8 * len(X))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
        
        print(f"\nTotal drawings: {len(X)}")
        print(f"Training: {len(X_train)}")
        print(f"Testing: {len(X_test)}")
        
        # Train
        y_train_one_hot = one_hot_encode(y_train, len(CATEGORIES))
        
        print("\nCreating neural network...")
        nn = NeuralNetwork(
            layer_sizes=[784, 256, 128, len(CATEGORIES)],
            activation='relu',
            learning_rate=0.01
        )
        
        print("\nTraining...")
        nn.train(X_train, y_train_one_hot, epochs=50, batch_size=16, verbose=True,
                validation_data=(X_test, y_test))
        
        # Evaluate
        train_acc = nn.evaluate(X_train, y_train)
        test_acc = nn.evaluate(X_test, y_test)
        
        print(f"\n✓ Training Accuracy: {train_acc:.2f}%")
        print(f"✓ Test Accuracy: {test_acc:.2f}%")
        
        # Save
        nn.save('doodle_model.pkl')
        with open('categories.pkl', 'wb') as f:
            pickle.dump(CATEGORIES, f)
        
        print("\n✓ Model saved! Now run doodle_app.py")
        print("  It will recognize YOUR drawing style!")
    
    def handle_events(self):
        """Handle input."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    x, y = event.pos
                    if x < CANVAS_SIZE:
                        self.drawing = True
                        self.draw_pixel(x, y)
            
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    self.drawing = False
            
            elif event.type == pygame.MOUSEMOTION:
                if self.drawing:
                    x, y = event.pos
                    if x < CANVAS_SIZE:
                        self.draw_pixel(x, y)
            
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    self.save_drawing()
                elif event.key == pygame.K_c:
                    self.clear_canvas()
                elif event.key == pygame.K_n:
                    self.current_category = (self.current_category + 1) % len(CATEGORIES)
                    print(f"\n→ Now drawing: {CATEGORIES[self.current_category]}")
                elif event.key == pygame.K_t:
                    self.train_model()
                elif event.key == pygame.K_q:
                    self.running = False
    
    def run(self):
        """Main loop."""
        while self.running:
            self.handle_events()
            
            self.screen.fill(WHITE)
            self.render_canvas()
            self.render_panel()
            
            pygame.display.flip()
            self.clock.tick(60)
        
        pygame.quit()
        self.save_data()
        print("\n✓ Data saved! Run again to continue collecting.")

if __name__ == "__main__":
    app = DataCollector()
    app.run()
