"""Encoder-decoder CNN with two skip (residual) connections.

The layout follows the student project this repo comes from: the fMRI slices
are treated as input channels, five conv blocks halve the resolution, five
blocks bring it back, and the decoder adds two encoder feature maps back in
before the last two upsamplings. The output is an RGB image with the same
height and width as the input volume.

``base_filters=64`` reproduces the original widths (64 ... 1024 channels);
smaller values give a much lighter model for CPU runs and tests.
"""

from __future__ import annotations

import keras
from keras import layers


def _block(x, filters: int):
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
    return x


def build_model(input_shape: tuple[int, int, int] = (64, 64, 50), base_filters: int = 64,
                out_channels: int = 3) -> keras.Model:
    height, width, _ = input_shape
    if height % 32 or width % 32:
        raise ValueError("height and width must be multiples of 32 (five 2x poolings); "
                         "use data.pad_to_multiple first")
    f = [base_filters * 2**i for i in range(5)]  # 64, 128, 256, 512, 1024 by default

    inp = keras.Input(shape=input_shape, name="fmri")
    x = _block(inp, f[0])
    x = layers.MaxPooling2D()(x)
    skip_1 = x                                    # 1/2 resolution, f[0] channels
    x = _block(x, f[1])
    x = layers.MaxPooling2D()(x)
    skip_2 = x                                    # 1/4 resolution, f[1] channels
    x = layers.MaxPooling2D()(_block(x, f[2]))
    x = layers.MaxPooling2D()(_block(x, f[3]))
    x = layers.MaxPooling2D()(_block(x, f[4]))    # bottleneck, 1/32 resolution

    x = layers.UpSampling2D()(_block(x, f[4]))
    x = layers.UpSampling2D()(_block(x, f[3]))
    x = layers.UpSampling2D()(_block(x, f[2]))
    x = layers.Add()([_block(x, f[1]), skip_2])
    x = layers.UpSampling2D()(x)
    x = layers.Add()([_block(x, f[0]), skip_1])
    x = layers.UpSampling2D()(x)
    out = layers.Conv2D(out_channels, 3, padding="same", activation="sigmoid", name="image")(x)
    return keras.Model(inp, out, name="fmri_to_image")
