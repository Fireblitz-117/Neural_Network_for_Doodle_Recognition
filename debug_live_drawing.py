"""
Debug tool: Draw something and see detailed predictions + what the model sees.
This helps identify if there's a mismatch between your drawing and training data.
"""
import pygame
import numpy as np
import pickle
from neural_network import NeuralNetwork

# Config
CANVAS_SIZE = 560
GRID_SIZE = 28
PIXEL_SIZE = CANVAS_SIZE // GRID_SIZE

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (200, 200, 200)
LIGHT_GRAY = (240, 240, 240)

class DebugDrawer:
    def __init__(self):
        pygame.init()
        # Wider window for side-by-side comparison
        self.screen = pygame.display.set_mode((CANVAS_SIZE * 2 + 400, CANVAS_SIZE))
        pygame.display.set_caption("Debug: Compare Your Drawing vs Training Data")

        self.canvas = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
        self.drawing = False
        self.brush_size = 0.3  # Match training and doodle app

        # Load model and training data
        self.model = NeuralNetwork.load('doodle_model.pkl')
        with open('categories.pkl', 'rb') as f:
            self.categories = pickle.load(f)
        with open('my_training_data.pkl', 'rb') as f:
            self.training_data = pickle.load(f)

        self.font = pygame.font.Font(None, 24)
        self.font_small = pygame.font.Font(None, 20)
        self.clock = pygame.time.Clock()
        self.running = True

        print("="*70)
        print("DEBUG MODE: Drawing Comparison")
        print("="*70)
        print("\nDraw on the LEFT canvas")
        print("See predictions and comparison on the RIGHT")
        print("\nControls:")
        print("  Left Mouse - Draw")
        print("  C - Clear")
        print("  Q - Quit")
        print("="*70)

    def draw_pixel(self, x, y):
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

    def clear_canvas(self):
        self.canvas = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)

    def render_canvas(self, offset_x=0, canvas_data=None):
        """Render a canvas at given x offset."""
        if canvas_data is None:
            canvas_data = self.canvas

        canvas_rect = pygame.Rect(offset_x, 0, CANVAS_SIZE, CANVAS_SIZE)
        pygame.draw.rect(self.screen, WHITE, canvas_rect)

        # Draw grid
        for i in range(GRID_SIZE + 1):
            pos = i * PIXEL_SIZE
            pygame.draw.line(self.screen, LIGHT_GRAY,
                           (offset_x + pos, 0), (offset_x + pos, CANVAS_SIZE), 1)
            pygame.draw.line(self.screen, LIGHT_GRAY,
                           (offset_x, pos), (offset_x + CANVAS_SIZE, pos), 1)

        # Draw pixels
        for y in range(GRID_SIZE):
            for x in range(GRID_SIZE):
                if canvas_data[y, x] > 0:
                    intensity = int(canvas_data[y, x] * 255)
                    rect = pygame.Rect(offset_x + x * PIXEL_SIZE + 1,
                                     y * PIXEL_SIZE + 1,
                                     PIXEL_SIZE - 1, PIXEL_SIZE - 1)
                    temp_surf = pygame.Surface((PIXEL_SIZE - 1, PIXEL_SIZE - 1))
                    temp_surf.fill(BLACK)
                    temp_surf.set_alpha(intensity)
                    self.screen.blit(temp_surf, rect)

        pygame.draw.rect(self.screen, GRAY, canvas_rect, 3)

    def render_info(self):
        """Render predictions and comparison info."""
        if np.sum(self.canvas) == 0:
            return

        # Get predictions
        input_data = self.canvas.flatten().reshape(1, -1)
        activations, _ = self.model.forward(input_data)
        predictions = activations[-1][0]

        # Get top 5
        top_indices = np.argsort(predictions)[-5:][::-1]

        # Render on right panel
        panel_x = CANVAS_SIZE * 2 + 20
        y_offset = 20

        # Title
        title = self.font.render("PREDICTIONS:", True, BLACK)
        self.screen.blit(title, (panel_x, y_offset))
        y_offset += 40

        # Top predictions
        for i, idx in enumerate(top_indices):
            category = self.categories[idx]
            prob = predictions[idx] * 100

            # Color code
            if i == 0:
                if prob > 70:
                    color = (46, 204, 113)  # Green
                elif prob > 40:
                    color = (66, 135, 245)  # Blue
                else:
                    color = (231, 76, 60)  # Red
            else:
                color = GRAY

            text = self.font_small.render(
                f"{i+1}. {category:10s} {prob:5.1f}%", True, color
            )
            self.screen.blit(text, (panel_x, y_offset))
            y_offset += 25

        # Statistics
        y_offset += 20
        stats_title = self.font.render("YOUR DRAWING:", True, BLACK)
        self.screen.blit(stats_title, (panel_x, y_offset))
        y_offset += 30

        mean_val = np.mean(self.canvas)
        nonzero_pct = np.mean(self.canvas > 0.01) * 100
        max_val = np.max(self.canvas)

        stats = [
            f"Mean: {mean_val:.4f}",
            f"Max: {max_val:.3f}",
            f"Pixels used: {nonzero_pct:.1f}%"
        ]

        for stat in stats:
            text = self.font_small.render(stat, True, BLACK)
            self.screen.blit(text, (panel_x, y_offset))
            y_offset += 22

        # Show example from training data for top prediction
        y_offset += 20
        top_cat = self.categories[top_indices[0]]
        example_title = self.font.render(f"TRAINING {top_cat.upper()}:", True, BLACK)
        self.screen.blit(example_title, (panel_x, y_offset))
        y_offset += 30

        if len(self.training_data[top_cat]) > 0:
            example = self.training_data[top_cat][0]

            # Render small version
            small_size = 140  # 5x pixel size
            small_pixel = small_size // GRID_SIZE

            example_rect = pygame.Rect(panel_x, y_offset, small_size, small_size)
            pygame.draw.rect(self.screen, WHITE, example_rect)

            for y in range(GRID_SIZE):
                for x in range(GRID_SIZE):
                    if example[y, x] > 0:
                        intensity = int(example[y, x] * 255)
                        rect = pygame.Rect(panel_x + x * small_pixel,
                                         y_offset + y * small_pixel,
                                         small_pixel, small_pixel)
                        temp_surf = pygame.Surface((small_pixel, small_pixel))
                        temp_surf.fill(BLACK)
                        temp_surf.set_alpha(intensity)
                        self.screen.blit(temp_surf, rect)

            pygame.draw.rect(self.screen, GRAY, example_rect, 2)

            y_offset += small_size + 10

            # Stats for training example
            ex_mean = np.mean(example)
            ex_nonzero = np.mean(example > 0.01) * 100

            ex_stats = [
                f"Training mean: {ex_mean:.4f}",
                f"Training pixels: {ex_nonzero:.1f}%"
            ]

            for stat in ex_stats:
                text = self.font_small.render(stat, True, GRAY)
                self.screen.blit(text, (panel_x, y_offset))
                y_offset += 20

    def handle_events(self):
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
                if event.key == pygame.K_c:
                    self.clear_canvas()
                elif event.key == pygame.K_q:
                    self.running = False

    def run(self):
        while self.running:
            self.handle_events()

            self.screen.fill(LIGHT_GRAY)

            # Render your drawing
            self.render_canvas(0)

            # Label
            label = self.font.render("YOUR DRAWING", True, BLACK)
            self.screen.blit(label, (10, CANVAS_SIZE - 30))

            # Render info panel
            self.render_info()

            pygame.display.flip()
            self.clock.tick(60)

        pygame.quit()

if __name__ == "__main__":
    app = DebugDrawer()
    app.run()
