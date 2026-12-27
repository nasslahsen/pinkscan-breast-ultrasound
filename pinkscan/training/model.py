"""Transfer-learning classifiers and their training-time augmentation."""

import keras
from keras import layers

from pinkscan.config import (
    BACKBONE_LAYER,
    CLASSIFIER_LAYER,
    IMAGE_SIZE,
    POOL_LAYER,
    RESCALE_LAYER,
)

# Backbone and the rescaling of 0-255 pixels its ImageNet weights expect.
ARCHITECTURES = {
    "MobileNetV2": (keras.applications.MobileNetV2, 1 / 127.5, -1.0),
    "EfficientNetV2B0": (keras.applications.EfficientNetV2B0, 1.0, 0.0),  # rescales inside
    "ResNet50V2": (keras.applications.ResNet50V2, 1 / 127.5, -1.0),
}


def build_model(
    dropout: float = 0.3, pretrained: bool = True, architecture: str = "MobileNetV2"
) -> keras.Model:
    """Input 0-255 RGB -> rescaling -> ImageNet backbone -> GAP -> dropout -> sigmoid.

    The app ships MobileNetV2; the others are for comparison in ``scripts/cross_validate.py``.

    The backbone is always called in inference mode so its BatchNorm statistics
    stay fixed during fine-tuning (standard Keras transfer-learning practice).
    ``pretrained=False`` builds the same graph without downloading ImageNet weights.
    """
    application, scale, offset = ARCHITECTURES[architecture]
    inputs = keras.Input(shape=(*IMAGE_SIZE, 3), name="image")
    x = layers.Rescaling(scale, offset=offset, name=RESCALE_LAYER)(inputs)
    backbone = application(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet" if pretrained else None,
    )
    # EfficientNetV2 looks its weights up by its own name, so the layer is named afterwards.
    backbone = keras.Model(backbone.input, backbone.output, name=BACKBONE_LAYER)
    backbone.trainable = False
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D(name=POOL_LAYER)(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name=CLASSIFIER_LAYER)(x)
    return keras.Model(inputs, outputs, name="pinkscan")


def unfreeze_top(model: keras.Model, n_layers: int) -> None:
    """Make the last ``n_layers`` of the backbone trainable, keeping BatchNorm frozen."""
    backbone = model.get_layer(BACKBONE_LAYER)
    backbone.trainable = True
    for layer in backbone.layers[:-n_layers]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


def augmentation(seed: int) -> keras.Sequential:
    """Mild, anatomy-preserving augmentation applied to training batches only."""
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=seed),
            layers.RandomRotation(0.03, seed=seed),
            layers.RandomZoom(0.1, seed=seed),
            layers.RandomTranslation(0.05, 0.05, seed=seed),
            layers.RandomContrast(0.15, seed=seed),
        ],
        name="augmentation",
    )


def compile_model(model: keras.Model, learning_rate: float) -> None:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc")],
    )
