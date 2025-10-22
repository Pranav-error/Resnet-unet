import os
import cv2
import pandas as pd
from tqdm import tqdm

# --- Configuration ---
IMAGE_DIR = 'original_images/test/'
COORDINATE_FILE_PATH = 'original_images/test/_annotations.csv' 
OUTPUT_DIR = 'images_with_markers/test'

# --- Marker settings ---
CIRCLE_RADIUS = 20
CIRCLE_COLOR = (0, 255, 0)  # Bright green in (Blue, Green, Red) format
CIRCLE_THICKNESS = 5
# --- End of Configuration ---

def main():
    """
    Loads images and bounding box coordinates, draws circles at the center
    of each box, and saves the new images.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    try:
        print(f"Loading coordinates from {COORDINATE_FILE_PATH}...")
        coords_df = pd.read_csv(COORDINATE_FILE_PATH)
        print("Coordinates loaded successfully.")
    except FileNotFoundError:
        print(f"[!] ERROR: Coordinate file not found at '{COORDINATE_FILE_PATH}'")
        return

    image_files = [f for f in os.listdir(IMAGE_DIR) if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    print(f"Found {len(image_files)} images. Starting process...")

    for filename in tqdm(image_files, desc="Marking images"):
        image_coords = coords_df[coords_df['filename'] == filename]
        
        if image_coords.empty:
            continue

        image_path = os.path.join(IMAGE_DIR, filename)
        image = cv2.imread(image_path)
        
        if image is not None:
            # Loop through each bounding box for this image
            for index, row in image_coords.iterrows():
                
                # --- THIS IS THE FIX ---
                # 1. Read the bounding box coordinates from the correct columns
                x_min = int(row['xmin'])
                y_min = int(row['ymin'])
                x_max = int(row['xmax'])
                y_max = int(row['ymax'])

                # 2. Calculate the center of the bounding box
                center_x = int((x_min + x_max) / 2)
                center_y = int((y_min + y_max) / 2)
                # --- END OF FIX ---
                
                # 3. Draw the circle on the calculated center point
                cv2.circle(image, (center_x, center_y), CIRCLE_RADIUS, CIRCLE_COLOR, CIRCLE_THICKNESS)

            output_path = os.path.join(OUTPUT_DIR, filename)
            cv2.imwrite(output_path, image)

    print(f"\nProcess complete. All marked images have been saved to the '{OUTPUT_DIR}' folder.")

if __name__ == '__main__':
    main()