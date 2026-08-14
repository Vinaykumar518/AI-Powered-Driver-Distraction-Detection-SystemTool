import tensorflow as tf
from tensorflow.keras import layers, models

def build_model(num_classes, image_size=(224, 224, 3), learning_rate=1e-4):
    base = tf.keras.applications.MobileNetV2(
        input_shape=image_size,
        include_top=False,
        weights="imagenet"
    )
    base.trainable = False

    model = models.Sequential([
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.30),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.20),
        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model
