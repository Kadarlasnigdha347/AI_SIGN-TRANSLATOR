import os
import random
import time
from PIL import Image, ImageDraw

# --- Configuration for New Data ---
# Note: Folder names cannot contain spaces, so we use underscores.
NEW_GESTURES = ['A', 'B', 'C', 'D', 'E', 'Thank_You', 'I_Love_You'] 
NUM_IMAGES_PER_GESTURE = 80 # Increased to 80 for better stability
DATA_DIR = 'data'
IMAGE_SIZE = (64, 64)

def create_mock_images():
    """Creates mock images simulating key visual features of the new ISL gestures."""
    print(f"Creating mock data structure for {len(NEW_GESTURES)} new instances in '{DATA_DIR}'...")

    for gesture in NEW_GESTURES:
        gesture_path = os.path.join(DATA_DIR, gesture)
        os.makedirs(gesture_path, exist_ok=True) 
        
        # Clear existing files before writing new ones
        for f in os.listdir(gesture_path):
            os.remove(os.path.join(gesture_path, f))

        # print(f"  -> Generating {NUM_IMAGES_PER_GESTURE} images for '{gesture}'...")

        for i in range(NUM_IMAGES_PER_GESTURE):
            # Create a consistent visual style (white feature on gray background)
            bg_color = (100, 100, 100)
            img = Image.new('RGB', IMAGE_SIZE, color=bg_color)
            draw = ImageDraw.Draw(img)
            feature_color = (255, 255, 255)
            
            # Simple shape simulation based on complexity:
            
            if gesture == 'A': # Fist/Thumb beside fingers
                draw.ellipse((10, 10, 54, 54), fill=feature_color, outline=(0, 0, 0))
            elif gesture == 'B': # Open palm/Flat hand (wide shape)
                draw.polygon([(5, 5), (59, 5), (59, 59), (5, 59)], fill=feature_color, outline=(0, 0, 0))
            elif gesture == 'C': # Curved hand/O-shape
                draw.arc((10, 10, 54, 54), start=45, end=315, fill=feature_color, width=5)
            elif gesture == 'D': # Index finger up
                draw.line([(32, 5), (32, 59)], fill=feature_color, width=3)
            elif gesture == 'E': # Relaxed/Curved fingers (complex line pattern)
                for x in range(15, 50, 8):
                    draw.line([(x, 10), (x, 50)], fill=feature_color, width=2)
                draw.line([(15, 30), (50, 30)], fill=feature_color, width=2)

            # More complex gestures simulating more motion/density
            elif gesture == 'Thank_You':
                 draw.ellipse((20, 20, 44, 44), fill=(0, 255, 0), outline=(0, 0, 0))
                 draw.line([(10, 32), (54, 32)], fill=(0, 255, 0), width=3)
            elif gesture == 'I_Love_You':
                 draw.arc((10, 10, 54, 54), start=0, end=180, fill=feature_color, width=5)
                 draw.line([(32, 5), (32, 59)], fill=feature_color, width=3)


            filename = os.path.join(gesture_path, f'{gesture}_{int(time.time()*1000)}_{i}.jpg')
            img.save(filename)
    
    print("\nMock Data creation complete! Ready for training.")

if __name__ == '__main__':
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("Error: Pillow (PIL) library is required to run this mock data script. Please install it using: pip install Pillow")
        exit()

    create_mock_images()
