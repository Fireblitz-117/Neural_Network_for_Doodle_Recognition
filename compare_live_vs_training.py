"""
Interactive tool: Draw cat, house, or apple and see how it compares to training data.
This will help you understand why your live drawings get different predictions.
"""
import pygame
import numpy as np
import pickle
from neural_network import NeuralNetwork

# Config
CANVAS_SIZE = 280
GRID_SIZE = 28
PIXEL_SIZE = CANVAS_SIZE // GRID_SIZE

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (200, 200, 200)
LIGHT_GRAY = (240, 240, 240)
RED = (231, 76, 60)
GREEN = (46, 204, 113)

class Comparator:
    def __init__(self):
        pygame.init()
        # 3 canvases: your drawing, training example 1, training example 2
        width = CANVAS_SIZE * 3 + 100
        height = CANVAS_SIZE + 200
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Compare: Your Drawing vs Training Data")

        self.canvas = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
        self.drawing = False
        self.brush_size = 0.3

        # Load model and data
        self.model = NeuralNetwork.load('doodle_model.pkl')
        with open('categories.pkl', 'rb') as f:
            self.categories = pickle.load(f)
        with open('my_training_data.pkl', 'rb') as f:
            self.training_data = pickle.load(f)

        self.font_large = pygame.font.Font(None, 32)
        self.font_small = pygame.font.Font(None, 20)
        self.clock = pygame.time.Clock()
        self.running = True

        self.current_category = 'cat'  # Start with cat
        self.available_cats = ['cat', 'house', 'apple']

        print("="*70)
        print("LIVE DRAWING COMPARATOR")
        print("="*70)
        print("\nDraw on the LEFT canvas")
        print("See how it compares to your TRAINING data on the right")
        print("\nControls:")
        print("  Mouse - Draw")
        print("  C - Clear")
        print("  N - Next category (cat -> house -> apple)")
        print("  Q - Quit")
        print("\nThis will help you see why your drawings might not match!")
        print("="*70)

    def draw_pixel(self, x, y, canvas_offset=0):
        x -= canvas_offset
        if x < 0 or x >= CANVAS_SIZE:
            return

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

    def render_canvas(self, canvas_data, offset_x, offset_y, label=""):
        # Draw canvas
        rect = pygame.Rect(offset_x, offset_y, CANVAS_SIZE, CANVAS_SIZE)
        pygame.draw.rect(self.screen, WHITE, rect)

        # Grid
        for i in range(GRID_SIZE + 1):
            pos = i * PIXEL_SIZE
            pygame.draw.line(self.screen, LIGHT_GRAY,
                           (offset_x + pos, offset_y),
                           (offset_x + pos, offset_y + CANVAS_SIZE), 1)
            pygame.draw.line(self.screen, LIGHT_GRAY,
                           (offset_x, offset_y + pos),
                           (offset_x + CANVAS_SIZE, offset_y + pos), 1)

        # Pixels
        for y in range(GRID_SIZE):
            for x in range(GRID_SIZE):
                if canvas_data[y, x] > 0:
                    intensity = int(canvas_data[y, x] * 255)
                    px_rect = pygame.Rect(offset_x + x * PIXEL_SIZE + 1,
                                        offset_y + y * PIXEL_SIZE + 1,
                                        PIXEL_SIZE - 1, PIXEL_SIZE - 1)
                    temp_surf = pygame.Surface((PIXEL_SIZE - 1, PIXEL_SIZE - 1))
                    temp_surf.fill(BLACK)
                    temp_surf.set_alpha(intensity)
                    self.screen.blit(temp_surf, px_rect)

        pygame.draw.rect(self.screen, GRAY, rect, 2)

        # Label
        if label:
            text = self.font_small.render(label, True, BLACK)
            self.screen.blit(text, (offset_x, offset_y - 25))

    def render_stats(self, canvas_data, offset_x, offset_y):
        """Render statistics under a canvas."""
        mean_val = np.mean(canvas_data)
        nonzero = np.mean(canvas_data > 0.01) * 100

        stats = [
            f"Mean: {mean_val:.4f}",
            f"Pixels: {nonzero:.1f}%"
        ]

        y = offset_y + CANVAS_SIZE + 10
        for stat in stats:
            text = self.font_small.render(stat, True, BLACK)
            self.screen.blit(text, (offset_x, y))
            y += 20

    def render(self):
        self.screen.fill(LIGHT_GRAY)

        # Title
        title = self.font_large.render(f"Category: {self.current_category.upper()}", True, BLACK)
        self.screen.blit(title, (10, 10))

        instructions = self.font_small.render("Press N to change category  |  Draw to compare", True, GRAY)
        self.screen.blit(instructions, (10, 45))

        y_offset = 80

        # Your drawing (left)
        self.render_canvas(self.canvas, 10, y_offset, "YOUR DRAWING")
        self.render_stats(self.canvas, 10, y_offset)

        # Get prediction
        if np.sum(self.canvas) > 0:
            input_data = self.canvas.flatten().reshape(1, -1)
            activations, _ = self.model.forward(input_data)
            predictions = activations[-1][0]

            predicted_idx = np.argmax(predictions)
            predicted_cat = self.categories[predicted_idx]
            confidence = predictions[predicted_idx] * 100

            # Show prediction
            pred_color = GREEN if predicted_cat == self.current_category else RED
            pred_text = self.font_small.render(
                f"Predicts: {predicted_cat} ({confidence:.1f}%)",
                True, pred_color
            )
            self.screen.blit(pred_text, (10, y_offset + CANVAS_SIZE + 50))

        # Training examples (middle and right)
        training_examples = self.training_data[self.current_category]
        if len(training_examples) >= 1:
            self.render_canvas(training_examples[0], CANVAS_SIZE + 40, y_offset,
                             f"TRAINING EXAMPLE #1")
            self.render_stats(training_examples[0], CANVAS_SIZE + 40, y_offset)

        if len(training_examples) >= 2:
            self.render_canvas(training_examples[1], CANVAS_SIZE * 2 + 70, y_offset,
                             f"TRAINING EXAMPLE #2")
            self.render_stats(training_examples[1], CANVAS_SIZE * 2 + 70, y_offset)

        # Instructions at bottom
        y = y_offset + CANVAS_SIZE + 90
        tips = [
            "Tips:",
            "- Compare your drawing style to training examples",
            "- Match the density (mean value) and coverage (pixels %)",
            "- Draw in similar positions on canvas",
        ]
        for tip in tips:
            text = self.font_small.render(tip, True, GRAY)
            self.screen.blit(text, (10, y))
            y += 20

    def next_category(self):
        idx = self.available_cats.index(self.current_category)
        self.current_category = self.available_cats[(idx + 1) % len(self.available_cats)]
        self.clear_canvas()
        print(f"\nNow drawing: {self.current_category}")

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False

            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    x, y = event.pos
                    self.drawing = True
                    self.draw_pixel(x, y, canvas_offset=10)

            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    self.drawing = False

            elif event.type == pygame.MOUSEMOTION:
                if self.drawing:
                    x, y = event.pos
                    self.draw_pixel(x, y, canvas_offset=10)

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_c:
                    self.clear_canvas()
                elif event.key == pygame.K_n:
                    self.next_category()
                elif event.key == pygame.K_q:
                    self.running = False

    def run(self):
        while self.running:
            self.handle_events()
            self.render()
            pygame.display.flip()
            self.clock.tick(60)

        pygame.quit()

if __name__ == "__main__":
    app = Comparator()
    app.run()
