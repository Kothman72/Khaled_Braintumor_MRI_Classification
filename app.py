import logging
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from PIL import Image, UnidentifiedImageError

from kaggle_config import get_model_path

st.set_page_config(
    page_title="Brain MRI classifier",
    page_icon=":material/neurology:",
    layout="wide",
)

load_dotenv(Path(__file__).resolve().parent / ".env")

# This order is the LabelEncoder mapping printed by the training notebook.
CLASS_NAMES = tuple(
    f"{tumor} {sequence}"
    for tumor in (
        "Astrocytoma",
        "Ependymoma",
        "Glioma",
        "Hemangiopericytoma",
        "Meningioma",
        "Neurocytoma",
        "Normal",
        "Oligodendroglioma",
        "Other",
        "Schwannoma",
    )
    for sequence in ("T1", "T1C+", "T2")
)


@st.cache_resource(max_entries=1)
def load_model():
    model_path = get_model_path()

    import tensorflow as tf

    model = tf.keras.models.load_model(model_path, compile=False)
    if model.input_shape[1:] != (224, 224, 3) or model.output_shape[-1] != len(CLASS_NAMES):
        raise ValueError("The model's input or output shape does not match the notebook.")
    return model


def predict(model, image_bytes):
    import tensorflow as tf

    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, (224, 224)) / 255.0
    scores = np.asarray(model(tf.expand_dims(image, 0), training=False))[0]
    if scores.shape != (len(CLASS_NAMES),) or not np.all(np.isfinite(scores)):
        raise ValueError("The model returned invalid prediction scores.")
    if np.any(scores < 0) or np.any(scores > 1) or not np.isclose(scores.sum(), 1, atol=1e-4):
        raise ValueError("The model returned scores that are not valid probabilities.")
    return sorted(zip(CLASS_NAMES, scores), key=lambda item: item[1], reverse=True)


st.title("Brain MRI classifier", icon=":material/neurology:")
st.caption("Explore a CNN trained on 30 brain MRI image classes.")
st.warning(
    "Research and educational use only. This model is not a medical device and "
    "must not be used for diagnosis or treatment decisions.",
    icon=":material/warning:",
)

upload_col, result_col = st.columns(2, gap="large")
with upload_col:
    st.subheader("1. Upload an MRI", icon=":material/upload_file:")
    st.caption("Use an image similar to the notebook's dataset. Do not upload identifiable patient data.")
    uploaded = st.file_uploader(
        "Choose an MRI image", type=["jpg", "jpeg", "png", "bmp"], max_upload_size=20
    )
    image_bytes = None
    if uploaded is not None:
        image_bytes = uploaded.getvalue()
        try:
            with Image.open(BytesIO(image_bytes)) as image:
                if image.format not in {"JPEG", "PNG", "BMP"}:
                    raise ValueError("Unsupported image format.")
                image.load()
                st.image(image, caption="Uploaded image", alt="Uploaded MRI image", width="stretch")
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            st.error("The image could not be opened. Please upload a valid JPG, PNG, or BMP.")
            image_bytes = None
    analyze = st.button(
        "Analyze image",
        type="primary",
        icon=":material/analytics:",
        disabled=image_bytes is None,
        width="stretch",
    )

with result_col:
    st.subheader("2. Review the result", icon=":material/insights:")
    if analyze and image_bytes is not None:
        try:
            with st.spinner("Loading the model and analyzing the image..."):
                predictions = predict(load_model(), image_bytes)
            label, score = predictions[0]
            st.metric("Top predicted class", label, border=True)
            st.metric("Model score", f"{score:.1%}", border=True)
            st.caption("Model scores are not calibrated clinical probabilities.")
            st.markdown("**Top three model scores**")
            for name, value in predictions[:3]:
                st.progress(float(value), text=f"{name} - {value:.1%}")
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            logging.exception("Model loading or inference failed")
            st.error(f"Could not analyze the image: {exc}")
    else:
        st.info("Upload an image and select **Analyze image** to see the model's top predictions.")
