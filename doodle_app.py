"""
Interactive Doodle Recognition App
Draw on the canvas and watch the AI guess what you're drawing!
Based on Sebastian Lague's Neural Network Experiments
"""

import pygame
import numpy as np
import pickle
from neural_network import NeuralNetwork
from pathlib import Path

# Initialize Pygame
pygame.init()

# Configuration
CANVAS_SIZE = 560  # Drawing canvas (28x28 scaled up 20x)
PANEL_WIDTH = 400  # Right panel for predictions
WINDOW_WIDTH = CANVAS_SIZE + PANEL_WIDTH
WINDOW_HEIGHT = CANVAS_SIZE
GRID_SIZE = 28  # Internal resolution
PIXEL_SIZE = CANVAS_SIZE // GRID_SIZE

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (200, 200, 200)
LIGHT_GRAY = (240, 240, 240)
BLUE = (66, 135, 245)
GREEN = (46, 204, 113)
RED = (231, 76, 60)

# Fonts
TITLE_FONT = pygame.font.Font(None, 36)
LABEL_FONT = pygame.font.Font(None, 28)
SMALL_FONT = pygame.font.Font(None, 22)


class DoodleApp:
    """Interactive doodle recognition application."""
    
    def __init__(self):
        """Initialize the app."""
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Doodle Recognition - Draw Something!")
        
        # Drawing state
        self.canvas = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
        self.drawing = False
        self.brush_size = 0.3  # Match training data brush size
        
        # Load model
        self.load_model()
        
        # Prediction state
        self.predictions = None
        self.top_prediction = None
        self.confidence = 0.0
        
        # UI state
        self.clock = pygame.time.Clock()
        self.running = True
        
        print("="*60)
        print("DOODLE RECOGNITION APP")
        print("="*60)
        print("\nControls:")
        print("  • Left Mouse: Draw")
        print("  • C Key: Clear canvas")
        print("  • Q/ESC: Quit")
        print("\nCategories:", ', '.join(self.categories))
        print("\nHave fun drawing! 🎨")
        print("="*60)
    
    def load_model(self):
        """Load the trained model and categories."""
        model_path = Path('doodle_model.pkl')
        categories_path = Path('categories.pkl')
        
        if not model_path.exists():
            print("Error: doodle_model.pkl not found!")
            print("Please run: python train_doodle_model.py")
            raise FileNotFoundError("Model not found")
        
        print("Loading trained model...")
        self.model = NeuralNetwork.load(str(model_path))
        
        with open(categories_path, 'rb') as f:
            self.categories = pickle.load(f)
        
        print(f"Model loaded with {len(self.categories)} categories")
    
    def draw_pixel(self, x, y):
        """Draw on the canvas at given position."""
        # Convert screen coords to grid coords
        grid_x = x // PIXEL_SIZE
        grid_y = y // PIXEL_SIZE
        
        # Draw with brush (anti-aliased circle)
        for dy in range(-int(self.brush_size), int(self.brush_size) + 1):
            for dx in range(-int(self.brush_size), int(self.brush_size) + 1):
                gx = grid_x + dx
                gy = grid_y + dy
                
                if 0 <= gx < GRID_SIZE and 0 <= gy < GRID_SIZE:
                    # Distance from center
                    dist = np.sqrt(dx**2 + dy**2)
                    if dist <= self.brush_size:
                        # Smooth falloff
                        intensity = 1.0 - (dist / (self.brush_size + 0.5))
                        self.canvas[gy, gx] = min(1.0, self.canvas[gy, gx] + intensity)
    
    def clear_canvas(self):
        """Clear the drawing canvas."""
        self.canvas = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
        self.predictions = None
        self.top_prediction = None
        self.confidence = 0.0
    
    def predict(self):
        """Run prediction on current canvas."""
        # Flatten canvas to match model input
        input_data = self.canvas.flatten()
        
        # Get predictions
        probabilities = self.model.calculate_outputs(input_data)[0]
        
        # Get top predictions
        top_indices = np.argsort(probabilities)[::-1]
        
        self.predictions = [
            (self.categories[idx], probabilities[idx] * 100)
            for idx in top_indices
        ]
        
        self.top_prediction = self.predictions[0][0]
        self.confidence = self.predictions[0][1]
    
    def render_canvas(self):
        """Render the drawing canvas."""
        # Draw white background
        canvas_rect = pygame.Rect(0, 0, CANVAS_SIZE, CANVAS_SIZE)
        pygame.draw.rect(self.screen, WHITE, canvas_rect)
        
        # Draw grid lines (subtle)
        for i in range(GRID_SIZE + 1):
            pos = i * PIXEL_SIZE
            pygame.draw.line(self.screen, LIGHT_GRAY, (pos, 0), (pos, CANVAS_SIZE), 1)
            pygame.draw.line(self.screen, LIGHT_GRAY, (0, pos), (CANVAS_SIZE, pos), 1)
        
        # Draw canvas pixels
        for y in range(GRID_SIZE):
            for x in range(GRID_SIZE):
                if self.canvas[y, x] > 0:
                    intensity = int(self.canvas[y, x] * 255)
                    color = (0, 0, 0)
                    rect = pygame.Rect(
                        x * PIXEL_SIZE + 1,
                        y * PIXEL_SIZE + 1,
                        PIXEL_SIZE - 1,
                        PIXEL_SIZE - 1
                    )
                    # Use intensity for alpha-like effect
                    temp_surf = pygame.Surface((PIXEL_SIZE - 1, PIXEL_SIZE - 1))
                    temp_surf.fill(color)
                    temp_surf.set_alpha(intensity)
                    self.screen.blit(temp_surf, rect)
        
        # Draw border
        pygame.draw.rect(self.screen, GRAY, canvas_rect, 3)
    
    def render_panel(self):
        """Render the prediction panel."""
        panel_x = CANVAS_SIZE
        
        # Background
        panel_rect = pygame.Rect(panel_x, 0, PANEL_WIDTH, WINDOW_HEIGHT)
        pygame.draw.rect(self.screen, LIGHT_GRAY, panel_rect)
        
        # Title
        title = TITLE_FONT.render("Predictions", True, BLACK)
        title_rect = title.get_rect(centerx=panel_x + PANEL_WIDTH // 2, top=20)
        self.screen.blit(title, title_rect)
        
        # Top prediction (large)
        if self.top_prediction:
            y_offset = 80
            
            # Category name
            name_text = TITLE_FONT.render(self.top_prediction.upper(), True, BLUE)
            name_rect = name_text.get_rect(centerx=panel_x + PANEL_WIDTH // 2, top=y_offset)
            self.screen.blit(name_text, name_rect)
            
            # Confidence
            conf_text = LABEL_FONT.render(f"{self.confidence:.1f}%", True, BLACK)
            conf_rect = conf_text.get_rect(centerx=panel_x + PANEL_WIDTH // 2, top=y_offset + 45)
            self.screen.blit(conf_text, conf_rect)
            
            # Progress bar
            bar_width = 300
            bar_height = 30
            bar_x = panel_x + (PANEL_WIDTH - bar_width) // 2
            bar_y = y_offset + 90
            
            # Background bar
            pygame.draw.rect(self.screen, WHITE, (bar_x, bar_y, bar_width, bar_height))
            pygame.draw.rect(self.screen, GRAY, (bar_x, bar_y, bar_width, bar_height), 2)
            
            # Filled bar
            fill_width = int((self.confidence / 100) * bar_width)
            if self.confidence > 50:
                bar_color = GREEN
            elif self.confidence > 25:
                bar_color = BLUE
            else:
                bar_color = RED
            pygame.draw.rect(self.screen, bar_color, (bar_x, bar_y, fill_width, bar_height))
            
            # Other predictions
            y_offset = 180
            other_title = LABEL_FONT.render("Other guesses:", True, BLACK)
            self.screen.blit(other_title, (panel_x + 20, y_offset))
            
            y_offset += 40
            for i, (category, prob) in enumerate(self.predictions[1:6]):  # Top 2-6
                # Category name
                cat_text = SMALL_FONT.render(f"{i+2}. {category}", True, BLACK)
                self.screen.blit(cat_text, (panel_x + 30, y_offset))
                
                # Probability
                prob_text = SMALL_FONT.render(f"{prob:.1f}%", True, GRAY)
                prob_rect = prob_text.get_rect(right=panel_x + PANEL_WIDTH - 30, centery=y_offset + 10)
                self.screen.blit(prob_text, prob_rect)
                
                # Small progress bar
                bar_width = PANEL_WIDTH - 60
                bar_height = 5
                bar_y = y_offset + 25
                pygame.draw.rect(self.screen, WHITE, (panel_x + 30, bar_y, bar_width, bar_height))
                fill_width = int((prob / 100) * bar_width)
                pygame.draw.rect(self.screen, GRAY, (panel_x + 30, bar_y, fill_width, bar_height))
                
                y_offset += 45
        
        else:
            # Instructions
            y_offset = 150
            instructions = [
                "Draw something!",
                "",
                "The AI will try to",
                "guess what you draw.",
                "",
                "Press C to clear"
            ]
            for line in instructions:
                text = LABEL_FONT.render(line, True, GRAY)
                text_rect = text.get_rect(centerx=panel_x + PANEL_WIDTH // 2, top=y_offset)
                self.screen.blit(text, text_rect)
                y_offset += 35
        
        # Controls at bottom
        y_offset = WINDOW_HEIGHT - 100
        controls = [
            "Controls:",
            "Left Mouse - Draw",
            "C - Clear",
            "Q - Quit"
        ]
        for line in controls:
            text = SMALL_FONT.render(line, True, GRAY)
            self.screen.blit(text, (panel_x + 20, y_offset))
            y_offset += 25
    
    def handle_events(self):
        """Handle user input events."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:  # Left click
                    x, y = event.pos
                    if x < CANVAS_SIZE:  # Inside canvas
                        self.drawing = True
                        self.draw_pixel(x, y)
            
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    self.drawing = False
                    # Predict when user stops drawing
                    if np.sum(self.canvas) > 0:  # Only if something drawn
                        self.predict()
            
            elif event.type == pygame.MOUSEMOTION:
                if self.drawing:
                    x, y = event.pos
                    if x < CANVAS_SIZE:
                        self.draw_pixel(x, y)
            
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_c:
                    self.clear_canvas()
                elif event.key == pygame.K_q or event.key == pygame.K_ESCAPE:
                    self.running = False
    
    def run(self):
        """Main application loop."""
        while self.running:
            self.handle_events()
            
            # Render
            self.screen.fill(WHITE)
            self.render_canvas()
            self.render_panel()
            
            pygame.display.flip()
            self.clock.tick(60)  # 60 FPS
        
        pygame.quit()
        print("\nThanks for drawing! 👋")


def main():
    """Run the doodle recognition app."""
    try:
        app = DoodleApp()
        app.run()
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("\nPlease train the model first:")
        print("  python train_doodle_model.py")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
