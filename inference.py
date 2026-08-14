import numpy as np
from PIL import Image
import tensorflow as tf

def load_model(model_path):
    return tf.keras.models.load_model(model_path)

def predict_frames(model, frames, class_names, image_size=(224, 224)):
    results = []

    for frame in frames:
        image = Image.fromarray(frame).resize(image_size)
        array = np.asarray(image, dtype=np.float32) / 255.0
        array = np.expand_dims(array, axis=0)

        probabilities = model.predict(array, verbose=0)[0]
        index = int(np.argmax(probabilities))

        results.append({
            "class": class_names[index],
            "confidence": float(probabilities[index]),
            "probabilities": probabilities.tolist()
        })

    return results

def aggregate_predictions(results):
    if not results:
        return None

    scores = {}
    counts = {}

    for result in results:
        label = result["class"]
        confidence = result["confidence"]
        scores[label] = scores.get(label, 0.0) + confidence
        counts[label] = counts.get(label, 0) + 1

    average_scores = {
        label: scores[label] / counts[label]
        for label in scores
    }

    final_class = max(average_scores, key=average_scores.get)

    return {
        "prediction": final_class,
        "confidence": average_scores[final_class],
        "class_scores": average_scores
    }
