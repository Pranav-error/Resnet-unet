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
BATCH_SIZE = 16 # Adjust if you get memory errors
EPOCHS = 300
MODEL_NAME = 'unet_model_final.h5'

# --- Dice Metric & Loss Functions ---
def dice_coefficient(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def focal_loss(y_true, y_pred, alpha=0.25, gamma=2.0):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    bce = K.binary_crossentropy(y_true_f, y_pred_f)
    p_t = y_true_f * y_pred_f + (1 - y_true_f) * (1 - y_pred_f)
    alpha_factor = y_true_f * alpha + (1 - y_true_f) * (1 - alpha)
    modulating_factor = K.pow((1.0 - p_t), gamma)
    return K.mean(alpha_factor * modulating_factor * bce)

# --- File Path Loader ---
def load_paths(image_dir, mask_dir):
    """
    Finds all mask files with common extensions and then finds their
    corresponding original image files.
    """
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
    print("--- Starting Final Standard U-Net Training ---")
    
    train_img_paths, train_mask_paths = load_paths(TRAIN_IMAGE_DIR, TRAIN_MASK_DIR)
    val_img_paths, val_mask_paths = load_paths(VALID_IMAGE_DIR, VALID_MASK_DIR)
    
    print(f"Found {len(train_img_paths)} training image/mask pairs.")
    print(f"Found {len(val_img_paths)} validation image/mask pairs.")

    if not train_img_paths or not val_img_paths:
        print("\n[!] ERROR: Could not find training or validation data.")
        return

    # Use data augmentation for the training set
    train_ds = create_dataset(train_img_paths, train_mask_paths, BATCH_SIZE, augment=True)
    val_ds = create_dataset(val_img_paths, val_mask_paths, BATCH_SIZE, augment=False)
    
    # Build the standard U-Net model
    model = build_unet_model(input_shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS))
    
    # Compile the model using the powerful Focal Loss
    model.compile(optimizer='adam', loss=focal_loss, metrics=[dice_coefficient])
    
    # Use Early Stopping to prevent overfitting and save the best model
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