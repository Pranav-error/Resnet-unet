import os
import glob
from data_loader import create_dataset, IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS
from unet_model import build_unet_model # Import the standard U-Net
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

# --- Configuration ---
TRAIN_IMAGE_DIR = 'original_images/train/'
TRAIN_MASK_DIR = 'bw_masks/train/'
VALID_IMAGE_DIR = 'original_images/valid/'
VALID_MASK_DIR = 'bw_masks/valid/'
BATCH_SIZE = 16
EPOCHS = 300
MODEL_NAME = 'unet_model_combined_loss.h5' # New name for this version

# --- Dice Metric & Combined Loss ---
def dice_coefficient(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def combined_loss(y_true, y_pred):
    # This loss directly optimizes for the Dice Score
    dice = 1 - dice_coefficient(y_true, y_pred)
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return bce + dice

# --- File Path Loader ---
def load_paths(image_dir, mask_dir):
    mask_paths = []
    for ext in ['*.jpg', '*.jpeg', '*.png']:
        mask_paths.extend(sorted(glob.glob(os.path.join(mask_dir, ext))))
    
    image_paths = []
    for mask_path in mask_paths:
        filename_no_ext = os.path.splitext(os.path.basename(mask_path))[0]
        found_image = False
        for ext in ['.jpg', '*.jpeg', '*.png']:
            image_path = os.path.join(image_dir, filename_no_ext + ext)
            if os.path.exists(image_path):
                image_paths.append(image_path)
                found_image = True
                break
    return image_paths, mask_paths

def main():
    print("--- Starting Standard U-Net Training with Combined Loss ---")
    
    train_img_paths, train_mask_paths = load_paths(TRAIN_IMAGE_DIR, TRAIN_MASK_DIR)
    val_img_paths, val_mask_paths = load_paths(VALID_IMAGE_DIR, VALID_MASK_DIR)
    
    print(f"Found {len(train_img_paths)} training image/mask pairs.")
    print(f"Found {len(val_img_paths)} validation image/mask pairs.")

    if not train_img_paths or not val_img_paths:
        print("\n[!] ERROR: Could not find training or validation data.")
        return

    train_ds = create_dataset(train_img_paths, train_mask_paths, BATCH_SIZE, augment=True)
    val_ds = create_dataset(val_img_paths, val_mask_paths, BATCH_SIZE, augment=False)
    
    model = build_unet_model(input_shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS))
    
    # Use a small learning rate for careful learning
    optimizer = Adam(learning_rate=1e-5)
    
    # --- THIS IS THE KEY CHANGE ---
    # Compile the model with the combined_loss function
    model.compile(optimizer=optimizer, loss=combined_loss, metrics=[dice_coefficient])
    
    early_stopping = EarlyStopping(
        monitor='val_dice_coefficient', 
        patience=10, 
        verbose=1, 
        mode='max',
        restore_best_weights=True
    )
    
    print("\nStarting model training...")
    model.fit(train_ds, epochs=EPOCHS, validation_data=val_ds, callbacks=[early_stopping])

    model.save(MODEL_NAME)
    print(f"--- Training complete. Model saved as '{MODEL_NAME}' ---")

if __name__ == '__main__':
    main()