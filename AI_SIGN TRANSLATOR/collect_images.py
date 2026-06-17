import cv2
import os
import time

# --- Configuration ---
GESTURES = ['hello', 'yes', ' water', 'food'] # The gestures we want to collect
NUM_IMAGES_PER_GESTURE = 50 # How many pictures to take for each gesture

# --- Create Data Directories ---
for gesture in GESTURES:
    path = os.path.join('data', gesture)
    os.makedirs(path, exist_ok=True) # Create 'data/hello' and 'data/yes' if they don't exist
    print(f"Ready to collect images for: {gesture} in {path}")

# --- Webcam Setup ---
cap = cv2.VideoCapture(0) # Open the default webcam (0)

if not cap.isOpened():
    print("Error: Could not open webcam. Please check permissions or if another app is using it.")
    exit() # Exit immediately if webcam fails

print("\n--- Image Collection Started ---")
print("Instructions:")
print("1. Stand in front of your webcam.")
print("2. When prompted, perform the specified hand gesture.")
print("3. Press 'S' to save a picture. Take a few seconds between each 'S' press.")
print("4. Press 'Q' to quit at any time (or when you've collected enough images).")
print("5. After finishing one gesture, the script will prompt you for the next.")

# Initialize key outside the loop, so it always exists
key = -1 # Arbitrary initial value that won't match 's' or 'q'

# --- Loop through each gesture for collection ---
for gesture_name in GESTURES:
    if key == ord('q'): # Check if 'q' was pressed in previous gesture, to exit outer loop
        break

    print(f"\n***** Collecting images for: '{gesture_name.upper()}' *****")
    image_count = 0
    while image_count < NUM_IMAGES_PER_GESTURE:
        ret, frame = cap.read() # Read a frame from the webcam
        if not ret:
            print("Failed to grab frame. Webcam might have disconnected or is in use.")
            key = ord('q') # Set key to 'q' to break outer loop gracefully
            break # Break inner while loop

        # Display instructions on the frame
        cv2.putText(frame, f"GESTURE: {gesture_name.upper()}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, f"IMAGES: {image_count}/{NUM_IMAGES_PER_GESTURE}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, "Press 'S' to SAVE, 'Q' to QUIT", (20, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow('Gesture Image Collector', frame) # Show the frame in a window

        key = cv2.waitKey(1) & 0xFF # Wait for a key press (1ms delay) and get the key value

        if key == ord('s'): # If 's' is pressed
            timestamp = int(time.time() * 1000) # Unique timestamp for filename
            filename = os.path.join('data', gesture_name, f'{gesture_name}_{timestamp}.jpg')
            cv2.imwrite(filename, frame) # Save the current frame
            image_count += 1
            print(f"Saved {filename}")
            time.sleep(0.5) # Small delay to avoid saving too many identical frames

        elif key == ord('q'): # If 'q' is pressed
            print("Quitting image collection.")
            break # Break inner while loop

# --- Clean up ---
cap.release() # Release the webcam
cv2.destroyAllWindows() # Close all OpenCV windows
print("\n--- Image Collection Finished ---")