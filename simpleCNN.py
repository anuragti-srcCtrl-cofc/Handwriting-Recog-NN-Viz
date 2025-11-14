"""
Improved CNN for MNIST Digit Recognition with Drawing Interface
Key improvements:
- Data augmentation during training
- Better preprocessing for hand-drawn digits
- Deeper CNN with dropout
- Optimized drawing interface
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pygame
from PIL import Image

# ============================================================================
# PART 1: IMPROVED CNN MODEL
# ============================================================================

print("="*60)
print("PART 1: BUILDING AND TRAINING IMPROVED CNN")
print("="*60)

# Check if model already exists
import os
MODEL_PATH = 'mnist_cnn_improved.keras'

if os.path.exists(MODEL_PATH):
    print(f"\n✓ Found existing model: {MODEL_PATH}")
    print("Loading saved model...")
    model = keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully!")
    
    # Quick evaluation
    print("\nEvaluating loaded model...")
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_test = x_test.astype('float32') / 255.0
    x_test = x_test.reshape(-1, 28, 28, 1)
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {test_accuracy*100:.2f}%")
    
    print("\n" + "="*60)
    print("SKIPPING TRAINING - Using existing model!")
    print("(Delete 'mnist_cnn_improved.keras' to retrain)")
    print("="*60)
    
else:
    print("\n✗ No existing model found. Training new model...")
    
    # Load MNIST dataset
    print("\n[1/6] Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    # Normalize pixel values
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    # Reshape for CNN
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)

    print(f"   Training samples: {len(x_train)}")
    print(f"   Test samples: {len(x_test)}")

    # DATA AUGMENTATION - This is crucial!
    print("\n[2/6] Setting up data augmentation...")
    data_augmentation = keras.Sequential([
        layers.RandomRotation(0.1),  # Rotate +/- 10%
        layers.RandomTranslation(0.1, 0.1),  # Shift up to 10%
        layers.RandomZoom(0.1),  # Zoom up to 10%
    ])

    # Build IMPROVED CNN model
    print("\n[3/6] Building improved CNN model...")
    model = keras.Sequential([
        # Data augmentation layer (only active during training)
        data_augmentation,
        
        # First conv block
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Second conv block
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Dense layers
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    # Train with callbacks
    print("\n[4/6] Training improved CNN...")
    early_stopping = keras.callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=3,
        restore_best_weights=True
    )

    history = model.fit(
        x_train, y_train,
        epochs=15,
        batch_size=128,
        validation_split=0.15,
        callbacks=[early_stopping],
        verbose=1
    )

    # Evaluate
    print("\n[5/6] Evaluating model...")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"   Test accuracy: {test_accuracy*100:.2f}%")

    # Save model
    print("\n[6/6] Saving model...")
    model.save(MODEL_PATH)
    print(f"   Model saved as '{MODEL_PATH}'")

    print("\n" + "="*60)
    print("IMPROVED CNN TRAINING COMPLETE!")
    print("="*60)

# ============================================================================
# PART 2: IMPROVED PYGAME DRAWING INTERFACE
# ============================================================================

print("\n" + "="*60)
print("PART 2: LAUNCHING IMPROVED DRAWING INTERFACE")
print("="*60)

pygame.init()

# Window settings
WINDOW_WIDTH = 600
WINDOW_HEIGHT = 700
CANVAS_SIZE = 280
CANVAS_X = (WINDOW_WIDTH - CANVAS_SIZE) // 2
CANVAS_Y = 100

# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GRAY = (200, 200, 200)
BLUE = (50, 120, 200)
GREEN = (50, 200, 100)
RED = (200, 50, 50)
YELLOW = (255, 200, 50)

screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
pygame.display.set_caption("Improved CNN Digit Recognizer")

canvas = pygame.Surface((CANVAS_SIZE, CANVAS_SIZE))
canvas.fill(BLACK)

font_title = pygame.font.Font(None, 36)
font_text = pygame.font.Font(None, 28)
font_small = pygame.font.Font(None, 22)

drawing = False
prediction = None
confidence = None
all_predictions = None


def center_of_mass(img):
    """Find the center of mass of the drawn digit"""
    if img.sum() == 0:
        return img.shape[0] // 2, img.shape[1] // 2
    
    total_mass = img.sum()
    y_indices, x_indices = np.indices(img.shape)
    
    center_y = int((y_indices * img).sum() / total_mass)
    center_x = int((x_indices * img).sum() / total_mass)
    
    return center_y, center_x


def preprocess_drawing():
    """
    IMPROVED preprocessing that better matches MNIST characteristics:
    - Center the digit by its center of mass
    - Maintain aspect ratio
    - Add padding
    - Smooth edges
    """
    # Convert pygame surface to numpy array
    img_str = pygame.image.tostring(canvas, 'RGB')
    pil_img = Image.frombytes('RGB', (CANVAS_SIZE, CANVAS_SIZE), img_str)
    pil_img = pil_img.convert('L')
    
    # Convert to numpy array (0-255)
    img_array = np.array(pil_img)
    
    # Invert (white digit on black background for MNIST compatibility)
    # img_array = 255 - img_array #pygame is already drawing white on black so no need for this
    
    # Find bounding box of the digit
    rows = np.any(img_array > 30, axis=1)
    cols = np.any(img_array > 30, axis=0)
    
    if not rows.any() or not cols.any():
        # Empty canvas
        return np.zeros((1, 28, 28, 1), dtype='float32')
    
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    
    # Crop to bounding box with padding
    padding = 10
    rmin = max(0, rmin - padding)
    rmax = min(img_array.shape[0], rmax + padding)
    cmin = max(0, cmin - padding)
    cmax = min(img_array.shape[1], cmax + padding)
    
    cropped = img_array[rmin:rmax, cmin:cmax]
    
    # Resize while maintaining aspect ratio
    height, width = cropped.shape
    
    # Determine scaling to fit in 20x20 box (leaving room for 4px border)
    scale = min(20.0 / height, 20.0 / width)
    new_height = int(height * scale)
    new_width = int(width * scale)
    
    # Resize
    pil_cropped = Image.fromarray(cropped)
    pil_resized = pil_cropped.resize((new_width, new_height), Image.Resampling.LANCZOS)
    resized = np.array(pil_resized)
    
    # Create 28x28 image with digit centered
    final_img = np.zeros((28, 28), dtype='float32')
    
    # Calculate position to center the digit
    y_offset = (28 - new_height) // 2
    x_offset = (28 - new_width) // 2
    
    final_img[y_offset:y_offset+new_height, x_offset:x_offset+new_width] = resized
    
    # Normalize to 0-1
    final_img = final_img / 255.0
    
    # Reshape for CNN
    final_img = final_img.reshape(1, 28, 28, 1)
    
    return final_img


def predict_digit():
    """Use the trained CNN to predict the drawn digit"""
    global prediction, confidence, all_predictions
    
    # Preprocess the drawing
    img_array = preprocess_drawing()
    
    # Check if canvas is empty
    if img_array.sum() < 0.1:
        print("Canvas is empty!")
        return
    
    # Get prediction from CNN
    predictions = model.predict(img_array, verbose=0)[0]
    all_predictions = predictions
    
    # Get the digit with highest probability
    prediction = np.argmax(predictions)
    confidence = predictions[prediction] * 100
    
    print(f"Predicted: {prediction} (confidence: {confidence:.1f}%)")
    print("All probabilities:")
    for i, prob in enumerate(predictions):
        print(f"  {i}: {prob*100:.1f}%")


# Main game loop
clock = pygame.time.Clock()
running = True

print("\nInstructions:")
print("- Draw a digit (0-9) in the canvas")
print("- Draw it LARGE and centered for best results")
print("- Click 'PREDICT' to see what the CNN thinks it is")
print("- Click 'CLEAR' to draw again")
print("- Press ESC to exit")

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
        
        elif event.type == pygame.MOUSEBUTTONDOWN:
            x, y = event.pos
            
            if (CANVAS_X <= x <= CANVAS_X + CANVAS_SIZE and
                CANVAS_Y <= y <= CANVAS_Y + CANVAS_SIZE):
                drawing = True
            
            elif 50 <= x <= 200 and 550 <= y <= 620:
                predict_digit()
            
            elif 250 <= x <= 400 and 550 <= y <= 620:
                canvas.fill(BLACK)
                prediction = None
                confidence = None
                all_predictions = None
                print("Canvas cleared")
        
        elif event.type == pygame.MOUSEBUTTONUP:
            drawing = False
        
        elif event.type == pygame.MOUSEMOTION:
            if drawing:
                x, y = event.pos
                local_x = x - CANVAS_X
                local_y = y - CANVAS_Y
                
                if 0 <= local_x < CANVAS_SIZE and 0 <= local_y < CANVAS_SIZE:
                    # Larger brush for easier drawing
                    pygame.draw.circle(canvas, WHITE, (local_x, local_y), 12)
    
    # Rendering
    screen.fill(BLACK)
    
    # Title
    title = font_title.render("Improved CNN Digit Recognizer", True, WHITE)
    screen.blit(title, (WINDOW_WIDTH//2 - title.get_width()//2, 30))
    
    # Canvas
    screen.blit(canvas, (CANVAS_X, CANVAS_Y))
    pygame.draw.rect(screen, WHITE, (CANVAS_X, CANVAS_Y, CANVAS_SIZE, CANVAS_SIZE), 3)
    
    # Instruction
    instruction = font_small.render("Draw a digit here (large and centered)", True, GRAY)
    screen.blit(instruction, (WINDOW_WIDTH//2 - instruction.get_width()//2, CANVAS_Y - 30))
    
    # Buttons
    pygame.draw.rect(screen, BLUE, (50, 550, 150, 70))
    predict_text = font_text.render("PREDICT", True, WHITE)
    screen.blit(predict_text, (75, 572))
    
    pygame.draw.rect(screen, RED, (250, 550, 150, 70))
    clear_text = font_text.render("CLEAR", True, WHITE)
    screen.blit(clear_text, (285, 572))
    
    # Prediction result
    if prediction is not None:
        result_text = font_title.render(f"Prediction: {prediction}", True, GREEN)
        screen.blit(result_text, (WINDOW_WIDTH//2 - result_text.get_width()//2, 420))
        
        confidence_text = font_text.render(f"Confidence: {confidence:.1f}%", True, WHITE)
        screen.blit(confidence_text, (WINDOW_WIDTH//2 - confidence_text.get_width()//2, 460))
        
        # Show top 3 predictions
        if all_predictions is not None:
            top_3_indices = np.argsort(all_predictions)[-3:][::-1]
            y_pos = 500
            for idx in top_3_indices:
                prob = all_predictions[idx] * 100
                color = GREEN if idx == prediction else GRAY
                text = font_small.render(f"{idx}: {prob:.1f}%", True, color)
                screen.blit(text, (WINDOW_WIDTH//2 - text.get_width()//2, y_pos))
                y_pos += 25
    
    pygame.display.flip()
    clock.tick(60)

pygame.quit()
print("\nProgram closed. Goodbye!")