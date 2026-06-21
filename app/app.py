import streamlit as st

from PIL import Image

from predictor import predict
from classes import CLASSES

st.title(
    "Traffic Sign Recognition"
)

uploaded_file = st.file_uploader(
    "Upload traffic sign image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file:

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    st.image(
        image,
        caption="Uploaded image"
    )

    if st.button("Predict"):

        class_id, confidence = predict(
            image
        )

        st.success(
            f"Class ID: {class_id}"
        )

        st.info(
            f"Confidence: {confidence:.2%}"
        )

        if class_id in CLASSES:

            st.write(
                f"Class: {CLASSES[class_id]}"
            )