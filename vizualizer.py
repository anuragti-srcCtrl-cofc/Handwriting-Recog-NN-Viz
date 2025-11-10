import pygame
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import sys

# Initialize Pygame
pygame.init()

# Constants
WINDOW_WIDTH = 1400
WINDOW_HEIGHT = 800
DRAWING_SIZE = 280  # 10x the MNIST size for easier drawing
MNIST_SIZE = 28
DRAWING_OFFSET_X = 50
DRAWING_OFFSET_Y = 50
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (200, 200, 200)
BLUE = (0, 100, 255)
RED = (255, 50, 50)
GREEN = (50, 255, 50)

# Load the trained model
print("Loading model...")
try:
    model = keras.models.load_model('mnist_model.keras')
    print("Model loaded successfully!")
    
    # Build the model by calling it once with dummy data
    dummy_input = np.zeros((1, 784))
    _ = model.predict(dummy_input, verbose=0)
    print("Model initialized!")
    
except Exception as e:
    print(f"Error: Could not load 'mnist_model.keras': {e}")
    print("Please run train_model.py first!")
    sys.exit(1)

# Create window
screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
pygame.display.set_caption("Neural Network Visualizer - Draw a Number")

# Drawing surface
drawing_surface = pygame.Surface((DRAWING_SIZE, DRAWING_SIZE))
drawing_surface.fill(BLACK)

# Font
font_large = pygame.font.Font(None, 48)
font_medium = pygame.font.Font(None, 32)
font_small = pygame.font.Font(None, 24)

# Variables
drawing = False
prediction = None
layer_activations = None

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
    
    # Invert colors (MNIST has white digits on black background)
    # img_array = 1.0 - img_array
    
    return img_array

def get_layer_outputs(input_data):
    """Get activations from each layer - simple iterative approach"""
    layer_outputs = []
    
    # Input layer (flattened)
    layer_outputs.append(input_data.flatten())
    
    # Reshape input for prediction
    current_output = input_data.reshape(1, -1)
    
    # Iterate through each layer and compute its output
    for layer in model.layers:
        # Call the layer directly on the current output
        current_output = layer(current_output, training=False)
        # Store the activation (remove batch dimension)
        layer_outputs.append(current_output.numpy()[0])
    
    return layer_outputs

def predict_digit(img_array):
    """Make prediction and get layer activations"""
    global prediction, layer_activations
    
    # Flatten for model input
    input_flat = img_array.flatten().reshape(1, -1)
    
    # Get prediction
    output = model.predict(input_flat, verbose=0)
    prediction = np.argmax(output[0])
    
    # Get layer activations
    layer_activations = get_layer_outputs(img_array.flatten())
    
    return prediction, output[0]

def draw_network_visualization():
    """Draw the neural network structure with activations"""
    if layer_activations is None:
        return
    
    # Network visualization area
    net_start_x = 400
    net_start_y = 100
    layer_spacing = 250
    
    # Layer configurations: (num_neurons, label)
    layers_config = [
        (16, "Input (784->16 shown)"),  # Show subset of input
        (16, "Hidden Layer 1 (16)"),
        (16, "Hidden Layer 2 (16)"),
        (10, "Output (10)")
    ]
    
    # For input layer, show only first 16 neurons for visualization
    display_activations = [
        layer_activations[0][:16],  # First 16 of input
        layer_activations[1],  # Hidden layer 1
        layer_activations[2],  # Hidden layer 2
        layer_activations[3]   # Output
    ]
    
    # Draw each layer
    for layer_idx, (num_neurons, label) in enumerate(layers_config):
        x = net_start_x + layer_idx * layer_spacing
        
        # Draw label
        label_surface = font_small.render(label, True, WHITE)
        screen.blit(label_surface, (x - label_surface.get_width()//2, net_start_y - 40))
        
        activations = display_activations[layer_idx]
        neuron_spacing = min(40, 500 / num_neurons)
        start_y = net_start_y + 250 - (num_neurons * neuron_spacing) / 2
        
        # Draw neurons
        for neuron_idx in range(num_neurons):
            y = start_y + neuron_idx * neuron_spacing
            
            # Color based on activation
            activation = activations[neuron_idx]
            intensity = int(min(255, activation * 255))
            color = (intensity, intensity, 255)
            
            # Draw neuron circle
            pygame.draw.circle(screen, color, (int(x), int(y)), 12)
            pygame.draw.circle(screen, WHITE, (int(x), int(y)), 12, 2)
            
            # Draw connections to next layer
            if layer_idx < len(layers_config) - 1:
                next_x = net_start_x + (layer_idx + 1) * layer_spacing
                next_num = layers_config[layer_idx + 1][0]
                next_spacing = min(40, 500 / next_num)
                next_start_y = net_start_y + 250 - (next_num * next_spacing) / 2
                
                for next_neuron in range(next_num):
                    next_y = next_start_y + next_neuron * next_spacing
                    
                    # Weight-based line opacity (simplified)
                    alpha = max(20, int(activation * 100))
                    color = (*WHITE[:3], alpha)
                    
                    pygame.draw.line(screen, GRAY, 
                                   (int(x) + 12, int(y)), 
                                   (int(next_x) - 12, int(next_y)), 1)
            
            # Show activation value for output layer
            if layer_idx == len(layers_config) - 1:
                value_text = font_small.render(
                    f"{neuron_idx}: {activation*100:.1f}%", 
                    True, WHITE if neuron_idx != prediction else GREEN
                )
                screen.blit(value_text, (x + 25, y - 10))

def draw_normalized_preview(img_array):
    """Draw the 28x28 normalized image"""
    preview_x = DRAWING_OFFSET_X
    preview_y = DRAWING_OFFSET_Y + DRAWING_SIZE + 40
    preview_size = 140
    
    # Title
    title = font_small.render("Normalized (28x28):", True, WHITE)
    screen.blit(title, (preview_x, preview_y - 30))
    
    # Scale up for display
    for i in range(MNIST_SIZE):
        for j in range(MNIST_SIZE):
            pixel_val = int(img_array[i, j] * 255)
            color = (pixel_val, pixel_val, pixel_val)
            pixel_size = preview_size // MNIST_SIZE
            pygame.draw.rect(screen, color, 
                           (preview_x + j * pixel_size, 
                            preview_y + i * pixel_size, 
                            pixel_size, pixel_size))

# Main loop
clock = pygame.time.Clock()
running = True

print("\nInstructions:")
print("- Draw a digit (0-9) in the box on the left")
print("- Click 'Predict' to see the neural network in action")
print("- Click 'Clear' to start over")
print("- Press ESC or close window to exit")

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
            
            # Check for Predict button
            elif 50 <= x <= 200 and 600 <= y <= 670:
                normalized = normalize_drawing()
                pred, probs = predict_digit(normalized)
                print(f"Predicted: {pred}")
            
            # Check for Clear button
            elif 220 <= x <= 370 and 600 <= y <= 670:
                drawing_surface.fill(BLACK)
                prediction = None
                layer_activations = None
                print("Canvas cleared")
        
        elif event.type == pygame.MOUSEBUTTONUP:
            drawing = False
        
        elif event.type == pygame.MOUSEMOTION and drawing:
            x, y = event.pos
            # Draw on the drawing surface
            local_x = x - DRAWING_OFFSET_X
            local_y = y - DRAWING_OFFSET_Y
            if 0 <= local_x < DRAWING_SIZE and 0 <= local_y < DRAWING_SIZE:
                pygame.draw.circle(drawing_surface, WHITE, (local_x, local_y), 15)
        
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
    
    # Clear screen
    screen.fill(BLACK)
    
    # Draw title
    title = font_large.render("Neural Network Digit Recognizer", True, WHITE)
    screen.blit(title, (WINDOW_WIDTH//2 - title.get_width()//2, 20))
    
    # Draw drawing canvas
    screen.blit(drawing_surface, (DRAWING_OFFSET_X, DRAWING_OFFSET_Y))
    pygame.draw.rect(screen, WHITE, 
                    (DRAWING_OFFSET_X, DRAWING_OFFSET_Y, DRAWING_SIZE, DRAWING_SIZE), 3)
    
    # Draw instruction text
    instruction = font_small.render("Draw a digit here", True, GRAY)
    screen.blit(instruction, (DRAWING_OFFSET_X + 70, DRAWING_OFFSET_Y - 30))
    
    # Draw buttons
    # Predict button
    pygame.draw.rect(screen, BLUE, (50, 600, 150, 70))
    predict_text = font_medium.render("Predict", True, WHITE)
    screen.blit(predict_text, (80, 620))
    
    # Clear button
    pygame.draw.rect(screen, RED, (220, 600, 150, 70))
    clear_text = font_medium.render("Clear", True, WHITE)
    screen.blit(clear_text, (258, 620))
    
    # Draw prediction result
    if prediction is not None:
        result_text = font_large.render(f"Prediction: {prediction}", True, GREEN)
        screen.blit(result_text, (50, 700))
        
        # Draw normalized preview
        normalized = normalize_drawing()
        draw_normalized_preview(normalized)
        
        # Draw network visualization
        draw_network_visualization()
    
    pygame.display.flip()
    clock.tick(60)

pygame.quit()
print("\nVisualization closed.")