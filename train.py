from pathlib import Path
from src.preprocessing import create_generators
from src.model import build_model
from src.utils import load_config

def main():
    config = load_config()

    data_dir = "data/processed"
    model_path = config["model"]["path"]

    image_size = (
        config["image"]["width"],
        config["image"]["height"]
    )

    train_gen, val_gen = create_generators(
        data_dir=data_dir,
        image_size=image_size,
        batch_size=config["training"]["batch_size"],
        validation_split=config["training"]["validation_split"],
        seed=config["training"]["seed"]
    )

    model = build_model(
        num_classes=train_gen.num_classes,
        image_size=(
            image_size[0],
            image_size[1],
            config["image"]["channels"]
        ),
        learning_rate=config["training"]["learning_rate"]
    )

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=config["training"]["epochs"]
    )

    model.save(model_path)
    print(f"Model saved to: {model_path}")

if __name__ == "__main__":
    main()
