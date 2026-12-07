"""Optional Streamlit viewer; install streamlit separately."""
import streamlit as st
from PIL import Image
from pathlib import Path
from backend_app import model, threshold, holdout_dir
from inference import prepare_image, classify, decode_image

st.set_page_config(page_title="Histology research demo")
st.title("Histology research demo")
st.warning("Research only. Not clinically validated. Do not use for diagnosis or upload patient data.")
if model is None or threshold is None:
    st.error("Model is not ready")
    st.stop()
options = sorted(Path(holdout_dir).glob("*/*.png"))
selected = st.selectbox("Sample image", options, format_func=lambda p: p.name)
if selected:
    image = decode_image(selected.read_bytes())
    st.image(image)
    _, batch = prepare_image(image)
    result = classify(model.predict(batch, verbose=0)[0][0], threshold)
    st.json(result)
