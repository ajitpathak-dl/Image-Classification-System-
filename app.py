"""The demo page. Start it with:  python -m streamlit run app.py"""
import json
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from src.predict import SURE, predict, predict_with_small_cnn, prepare_small

ROOT = Path(__file__).parent
SAMPLES = sorted((ROOT / "sample").glob("*.jpg"))


def percent(value):
    """Never show 100% or 0%, because the model is never completely certain."""
    if value > 0.99:
        return "over 99%"
    return "under 1%" if value < 0.01 else f"{value:.0%}"


def show_ranking(ranking):
    for name, probability in ranking[:3]:
        st.progress(probability, text=f"{name}: {percent(probability)}")


st.set_page_config(page_title="Clothing Image Classifier", page_icon="👕", layout="centered")
st.title("Clothing Image Classifier")
st.write("Upload a photo of one clothing item, and the model says which type it is. It knows 10 types: T-shirt, "
         "long-sleeve top, shirt, jacket or coat, dress, skirt, trousers, shorts, shoes and hat.")
st.caption("For the best result, show one whole item, upright and not worn by a person.")

upload = st.file_uploader("Upload a photo", type=["png", "jpg", "jpeg", "webp"])
choice = st.selectbox("Or try a sample", SAMPLES, format_func=lambda path: path.stem.replace("_", " ").capitalize(),
                      index=None, placeholder="Choose a sample photo")
source = upload or choice
if source is None:
    st.info("Upload a photo or choose a sample to see the prediction.")
    st.stop()

try:
    photo = ImageOps.exif_transpose(Image.open(source))            # turn phone photos the right way up
    ranking = predict(photo)
except (UnidentifiedImageError, OSError):
    st.error("This file could not be opened as an image. Please try another one.")
    st.stop()

name, confidence = ranking[0]
st.header(f"{name} ({percent(confidence)})")
if confidence < SURE:
    st.warning("The model is not sure about this one. Try a photo that shows only this item, upright and in good "
               "light.")

left, right = st.columns(2, gap="large")
left.image(photo, caption="Your photo", width="stretch")
with right:
    st.markdown("**Three most likely types**")
    show_ranking(ranking)

with st.expander("What would the small CNN say?"):
    st.write("The small CNN from part 1 of this project learned only from small gray product images (Fashion-MNIST). A "
             "real photo must be shrunk to 28 x 28 pixels for it, so many details are lost.")
    left, right = st.columns(2, gap="large")
    left.image(prepare_small(photo), caption="What the small CNN sees", width="stretch", clamp=True)
    with right:
        show_ranking(predict_with_small_cnn(photo))

test = json.loads((ROOT / "results" / "photo_metrics.json").read_text(encoding="utf-8"))
st.caption(f"The model was right on {test['accuracy']:.0%} of {test['photos']} real photos that it had never seen. It will "
           "still choose one of its 10 types for a photo of anything else.")
