import tensorflow as tf
from tensorflow.keras.layers import Conv2DTranspose, concatenate, Conv2D, Input
from tensorflow.keras.applications import ResNet50

def build_resnet_unet_model(input_shape=(256, 256, 3)):
    """
    Builds a U-Net model using a pre-trained ResNet50 as the encoder.
    """
    # 1. Load the pre-trained ResNet50 Encoder
    encoder = ResNet50(input_shape=input_shape, include_top=False, weights='imagenet')

    # 2. Identify the layers for skip connections
    skip_connection_names = [
        "conv1_relu",       # Output shape: (128, 128, 64)
        "conv2_block3_out", # Output shape: (64, 64, 256)
        "conv3_block4_out", # Output shape: (32, 32, 512)
        "conv4_block6_out", # Output shape: (16, 16, 1024)
    ]
    encoder_outputs = [encoder.get_layer(name).output for name in skip_connection_names]

    # The final output of the encoder will be our bottleneck
    bottleneck = encoder.output # Output shape: (8, 8, 2048)

    # 3. Build the Decoder (the up-sampling path)
    d1 = Conv2DTranspose(1024, (3, 3), strides=2, padding="same", activation="relu")(bottleneck)
    d1 = concatenate([d1, encoder_outputs[3]])

    d2 = Conv2DTranspose(512, (3, 3), strides=2, padding="same", activation="relu")(d1)
    d2 = concatenate([d2, encoder_outputs[2]])

    d3 = Conv2DTranspose(256, (3, 3), strides=2, padding="same", activation="relu")(d2)
    d3 = concatenate([d3, encoder_outputs[1]])

    d4 = Conv2DTranspose(64, (3, 3), strides=2, padding="same", activation="relu")(d3)
    d4 = concatenate([d4, encoder_outputs[0]])
    # Final upsampling step to get back to the original image size
    d5 = Conv2DTranspose(32, (3, 3), strides=2, padding="same", activation="relu")(d4)

    # 4. Output Layer
    outputs = Conv2D(1, (1, 1), activation='sigmoid')(d5)
    # Assemble the entire model by defining its inputs (from the encoder) and final outputs.
    model = tf.keras.Model(inputs=encoder.input, outputs=outputs)
    return model