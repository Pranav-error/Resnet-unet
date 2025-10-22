import os
import glob
import cv2
import numpy as np
import tensorflow as tf
from tqdm import tqdm
from unet_model import build_unet_model # Imports your U-Net architecture

# --- Configuration ---
# IMPORTANT: Update this path to your trained U-Net weights file
MODEL_PATH = 'unet_model_combined_loss.h5' 

# Paths to your data and where to save the results
TEST_IMAGE_DIR = 'original_images/test/'
OUTPUT_DIR = 'predictions_unet/'

# Image dimensions
IMG_HEIGHT = 256
IMG_WIDTH = 256
# --- End of Configuration ---

def main():
    """
    Loads a trained U-Net model, predicts masks for all test images,
    and saves the results.
    """
    # Create the output directory if it doesn't exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Build the model structure and load the trained weights
    print(f"Loading model architecture from unet_model.py...")
    model = build_unet_model(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3))
    
    print(f"Loading trained weights from {MODEL_PATH}...")
    try:
        model.load_weights(MODEL_PATH)
    except Exception as e:
        print(f"\n[!] ERROR: Could not load model weights. Make sure the MODEL_PATH is correct.")
        print(f"   Details: {e}")
        return
    print("Model loaded successfully.")

    # 2. Find all images in the test directory
    image_paths = sorted(glob.glob(os.path.join(TEST_IMAGE_DIR, '*.*')))
    
    print(f"\nStarting prediction on {len(image_paths)} test images...")

    # 3. Loop through each image, predict, and save the mask
    for image_path in tqdm(image_paths, desc="Predicting masks"):
        try:
            # Load and preprocess the image
            img = tf.keras.utils.load_img(image_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
            img_array = tf.keras.utils.img_to_array(img) / 255.0
            img_batch = np.expand_dims(img_array, axis=0) # Add batch dimension for the model

            # Predict the mask using the loaded model
            predicted_mask_raw = model.predict(img_batch, verbose=0)[0]

            # Convert the prediction (0.0-1.0) into a binary mask (0 or 255)
            predicted_mask_binary = (predicted_mask_raw < 0.5).astype(np.uint8) * 255
            
            # Save the predicted mask as a PNG file
            filename = os.path.basename(image_path)
            output_path = os.path.join(OUTPUT_DIR, filename.split('.')[0] + '.png')
            cv2.imwrite(output_path, predicted_mask_binary)

        except Exception as e:
            print(f"\nWarning: Skipping file {os.path.basename(image_path)} due to error: {e}")
            continue

    print(f"\n--- Prediction Complete ---")
    print(f"All predicted masks have been saved to the '{OUTPUT_DIR}' folder.")

if __name__ == '__main__':
    main()