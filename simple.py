import pygame
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import sys

# Initialize Pygame
pygame.init()

# Constants
WINDOW_WIDTH = 600
WINDOW_HEIGHT = 600
DRAWING_SIZE = 400
DRAWING_OFFSET_X = 100
DRAWING_OFFSET_Y = 50
MNIST_SIZE = 28
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (200, 200, 200)
BLUE = (0, 100, 255)
RED = (255, 50, 50)

# Load the trained model
print("Loading model...")
try:
    model = keras.models.load_model('mnist_model.keras')
    print("Model loaded successfully!")
    
    # Initialize the model
    dummy_input = np.zeros((1, 784))
    _ = model.predict(dummy_input, verbose=0)
    print("Model initialized!")
    
except Exception as e:
    print(f"Error: Could not load 'mnist_model.keras': {e}")
    print("Please run train_model.py first!")
    sys.exit(1)

# Create window
screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
pygame.display.set_caption("Simple Digit Recognizer")

# Drawing surface
drawing_surface = pygame.Surface((DRAWING_SIZE, DRAWING_SIZE))
drawing_surface.fill(BLACK)

# Font
font_medium = pygame.font.Font(None, 36)
font_small = pygame.font.Font(None, 24)

# Variables
drawing = False

def normalize_drawing():
    """Convert drawing to 28x28 grayscale array like MNIST"""
    # Convert pygame surface to PIL Image
    img_str = pygame.image.tostring(drawing_surface, 'RGB')
    pil_img = Image.frombytes('RGB', (DRAWING_SIZE, DRAWING_SIZE), img_str)
    
    # Convert to grayscale
    pil_img = pil_img.convert('L')
    
    # Resize to 28x28
    pil_img = pil_img.resize((MNIST_SIZE, MNIST_SIZE), Image.Resampling.LANCZOS)
    
    # Convert to numpy array and normalize
    img_array = np.array(pil_img).astype('float32') / 255.0
    
    return img_array

def predict_digit(img_array):
    """Make prediction"""
    # Flatten for model input
    input_flat = img_array.flatten().reshape(1, -1)
    
    # Get prediction
    output = model.predict(input_flat, verbose=0)
    prediction = np.argmax(output[0])
    confidence = output[0][prediction] * 100
    
    return prediction, confidence, output[0]

# Main loop
clock = pygame.time.Clock()
running = True

print("\n" + "="*50)
print("Simple Digit Recognizer")
print("="*50)
print("Instructions:")
print("- Draw a digit (0-9) in the black canvas")
print("- Click 'Predict' to see the prediction in console")
print("- Click 'Clear' to start over")
print("- Press ESC or close window to exit")
print("="*50 + "\n")

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        
        elif event.type == pygame.MOUSEBUTTONDOWN:
            x, y = event.pos
            
            # Check if clicking in drawing area
            if (DRAWING_OFFSET_X <= x <= DRAWING_OFFSET_X + DRAWING_SIZE and
                DRAWING_OFFSET_Y <= y <= DRAWING_OFFSET_Y + DRAWING_SIZE):
                drawing = True
            
            # Check for Predict button (left button)
            elif 100 <= x <= 250 and 500 <= y <= 560:
                normalized = normalize_drawing()
                pred, conf, probs = predict_digit(normalized)
                
                print("\n" + "-"*50)
                print(f"PREDICTION: {pred}")
                print(f"Confidence: {conf:.2f}%")
                print("-"*50)
                print("All probabilities:")
                for digit in range(10):
                    bar = "█" * int(probs[digit] * 50)
                    print(f"  {digit}: {probs[digit]*100:5.2f}% {bar}")
                print("-"*50 + "\n")
            
            # Check for Clear button (right button)
            elif 350 <= x <= 500 and 500 <= y <= 560:
                drawing_surface.fill(BLACK)
                print("Canvas cleared.")
        
        elif event.type == pygame.MOUSEBUTTONUP:
            drawing = False
        
        elif event.type == pygame.MOUSEMOTION and drawing:
            x, y = event.pos
            # Draw on the drawing surface
            local_x = x - DRAWING_OFFSET_X
            local_y = y - DRAWING_OFFSET_Y
            if 0 <= local_x < DRAWING_SIZE and 0 <= local_y < DRAWING_SIZE:
                pygame.draw.circle(drawing_surface, WHITE, (local_x, local_y), 20)
        
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
    
    # Clear screen
    screen.fill(BLACK)
    
    # Draw title
    title = font_medium.render("Draw a Digit", True, WHITE)
    screen.blit(title, (WINDOW_WIDTH//2 - title.get_width()//2, 10))
    
    # Draw drawing canvas
    screen.blit(drawing_surface, (DRAWING_OFFSET_X, DRAWING_OFFSET_Y))
    pygame.draw.rect(screen, WHITE, 
                    (DRAWING_OFFSET_X, DRAWING_OFFSET_Y, DRAWING_SIZE, DRAWING_SIZE), 3)
    
    # Draw buttons
    # Predict button (left)
    pygame.draw.rect(screen, BLUE, (100, 500, 150, 60))
    predict_text = font_medium.render("Predict", True, WHITE)
    screen.blit(predict_text, (125, 515))
    
    # Clear button (right)
    pygame.draw.rect(screen, RED, (350, 500, 150, 60))
    clear_text = font_medium.render("Clear", True, WHITE)
    screen.blit(clear_text, (385, 515))
    
    pygame.display.flip()
    clock.tick(60)

pygame.quit()
print("\nProgram closed. Goodbye!")