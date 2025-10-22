import tensorflow as tf
import numpy as np
import os

IMG_WIDTH = 256
IMG_HEIGHT = 256
IMG_CHANNELS = 3

# --- Augmentation Pipeline ---
# This defines the random transformations to apply to the training data.
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.2),
    tf.keras.layers.RandomZoom(0.2)
])

def load_and_preprocess(image_path, mask_path):
    """Loads and preprocesses a single image and its mask."""
    image = tf.io.read_file(image_path)
    # Use the more robust decode_image function
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image = tf.image.resize(image, [IMG_HEIGHT, IMG_WIDTH])

    mask = tf.io.read_file(mask_path)
    mask = tf.image.decode_image(mask, channels=1, expand_animations=False)
    mask = tf.image.resize(mask, [IMG_HEIGHT, IMG_WIDTH])
    
    image = image / 255.0
    # Binarize the mask by checking for any non-black pixel
    mask = tf.cast(mask > 0, dtype=tf.float32)

    return image, mask

def create_dataset(image_paths, mask_paths, batch_size, augment=False):
    """
    Creates a TensorFlow dataset from file paths. Now accepts an 'augment' argument.
    """
    dataset = tf.data.Dataset.from_tensor_slices((image_paths, mask_paths))
    dataset = dataset.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    
    # Apply augmentation only if 'augment' is set to True
    if augment:
        dataset = dataset.map(lambda x, y: (data_augmentation(x, training=True), y),
                              num_parallel_calls=tf.data.AUTOTUNE)
    
    dataset = dataset.shuffle(buffer_size=len(image_paths))
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)

    return dataset