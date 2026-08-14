import os
import tempfile
import streamlit as st

from src.utils import load_config, get_class_names
from src.video_processor import extract_frames
from src.inference import load_model, predict_frames, aggregate_predictions

st.set_page_config(
    page_title="Driver Distraction Detection",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 AI-Powered Driver Distraction Detection")
st.write("Upload a driver video to analyze driving behavior frame by frame.")

config = load_config()
model_path = config["model"]["path"]
data_dir = "data/processed"

if not os.path.exists(model_path):
    st.warning(
        "No trained model was found. Train the model first with "
        "`python training/train.py`."
    )
    st.stop()

class_names = get_class_names(data_dir)

if len(class_names) < 2:
    st.error("Add at least two class folders under data/processed/ before inference.")
    st.stop()

model = load_model(model_path)

uploaded_file = st.file_uploader(
    "Upload a video",
    type=["mp4", "avi", "mov", "mkv"]
)

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp:
        temp.write(uploaded_file.read())
        video_path = temp.name

    st.video(video_path)

    if st.button("Analyze Video"):
        with st.spinner("Extracting frames and analyzing driver behavior..."):
            frames = extract_frames(
                video_path,
                config["video"]["sample_every_n_frames"]
            )

            results = predict_frames(
                model,
                frames,
                class_names,
                (
                    config["image"]["width"],
                    config["image"]["height"]
                )
            )

            summary = aggregate_predictions(results)

        if summary:
            st.success(
                f"Predicted behavior: {summary['prediction']} "
                f"({summary['confidence']:.2%} confidence)"
            )

            st.subheader("Class Scores")
            st.bar_chart(summary["class_scores"])

            st.subheader("Frame-Level Results")
            st.dataframe(
                [
                    {
                        "Frame": i + 1,
                        "Prediction": r["class"],
                        "Confidence": f"{r['confidence']:.2%}"
                    }
                    for i, r in enumerate(results)
                ],
                use_container_width=True
            )

        try:
            os.remove(video_path)
        except OSError:
            pass
