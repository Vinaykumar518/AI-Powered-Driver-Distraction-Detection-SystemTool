from tensorflow.keras.preprocessing.image import ImageDataGenerator

def create_generators(data_dir, image_size=(224, 224), batch_size=32, validation_split=0.2, seed=42):
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=validation_split,
        rotation_range=10,
        width_shift_range=0.10,
        height_shift_range=0.10,
        zoom_range=0.10,
        horizontal_flip=True
    )

    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=validation_split
    )

    train_gen = train_datagen.flow_from_directory(
        data_dir,
        target_size=image_size,
        batch_size=batch_size,
        class_mode="categorical",
        subset="training",
        seed=seed
    )

    val_gen = val_datagen.flow_from_directory(
        data_dir,
        target_size=image_size,
        batch_size=batch_size,
        class_mode="categorical",
        subset="validation",
        seed=seed,
        shuffle=False
    )

    return train_gen, val_gen
