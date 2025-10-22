import os
import cv2
import glob
import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K
from tqdm import tqdm

# --- Configuration (Make sure these paths are correct) ---
MODEL_PATH = 'new_unet_model.h5' # The model you just trained
TEST_IMAGE_DIR = 'test/'
TEST_MASK_DIR = 'original_images/test/'
OUTPUT_DIR = 'predictions/' # A new folder to save the results

IMG_HEIGHT = 256
IMG_WIDTH = 256

# --- Custom Functions (Required for loading the model) ---
def dice_coefficient(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def combined_loss(y_true, y_pred):
    dice = 1 - dice_coefficient(y_true, y_pred)
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return bce + dice

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    # custom loss and metric functions that were used during training.
    print("Loading trained U-Net model...")
    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={'combined_loss': combined_loss, 'dice_coefficient': dice_coefficient}
    )
    print("Model loaded successfully.")

    # Find all test mask files (ensure they are .jpg)
    mask_paths = sorted(glob.glob(os.path.join(TEST_MASK_DIR, '*.jpg')))

    dice_scores = []
    print(f"\nStarting prediction on {len(mask_paths)} test images...")

    for mask_path in tqdm(mask_paths, desc="Predicting masks"):
        filename = os.path.splitext(os.path.basename(mask_path))[0]
        image_path_found = None
        for ext in ['.jpg', '.jpeg', '.png']:
            potential_path = os.path.join(TEST_IMAGE_DIR, filename + ext)
            if os.path.exists(potential_path):
                image_path_found = potential_path
                break
        if not image_path_found:
            continue
        # Load and preprocess the image to match the model's input requirements
        img = tf.io.read_file(image_path_found)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, [IMG_HEIGHT, IMG_WIDTH])
        img = img / 255.0
        img_batch = np.expand_dims(img, axis=0)

        predicted_mask_raw = model.predict(img_batch, verbose=0)[0]
        # Convert the predicted mask to binary format
        gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        gt_mask = cv2.resize(gt_mask, (IMG_WIDTH, IMG_HEIGHT))
        gt_mask = (gt_mask > 127).astype(np.float32)

        score = dice_coefficient(tf.convert_to_tensor(gt_mask), tf.convert_to_tensor(predicted_mask_raw))
        dice_scores.append(score)
    
        predicted_mask_binary = (predicted_mask_raw > 0.5).astype(np.uint8) * 255
        output_path = os.path.join(OUTPUT_DIR, filename + '.png')
        cv2.imwrite(output_path, predicted_mask_binary)

    if dice_scores:
        average_dice = np.mean(dice_scores)
        print("\n--- Batch Prediction Complete ---")
        print(f"Average Dice Score over {len(dice_scores)} test images: {average_dice:.4f}")
    else:
        print("No test masks found. Please ensure masks have been generated for the 'test' set.")

if __name__ == '__main__':
    main()