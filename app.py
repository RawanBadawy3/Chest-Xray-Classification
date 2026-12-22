
import streamlit as st
import numpy as np
import joblib
from PIL import Image
from skimage.feature import hog

# Page configuration
st.set_page_config(
    page_title="Chest X-Ray Classification",
    page_icon="🩻",
    layout="centered"
)

# Load model
MODEL_PATH = "best_chest_xray_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

package = load_model()

model = package["model"]
threshold = package["threshold"]
IMG_SIZE = tuple(package["img_size"])
NORMALIZATION_FACTOR = package["normalization_factor"]
hog_params = package["hog_params"]

# App title
st.title("🩻 Chest X-Ray Classification")
st.write("Machine Learning Based Pneumonia Detection")
st.divider()

st.info(
    "Upload a chest X-ray image to classify it as NORMAL or PNEUMONIA."
)

# Upload image
uploaded_file = st.file_uploader(
    "Upload Chest X-Ray Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Chest X-Ray",
        use_container_width=True
    )

    if st.button("Predict", type="primary"):

        with st.spinner("Analyzing image..."):

            img = image.convert("L")
            img = img.resize(IMG_SIZE, Image.Resampling.LANCZOS)

            image_array = np.array(img, dtype=np.float32)
            image_array /= NORMALIZATION_FACTOR

            features = hog(
                image_array,
                orientations=hog_params["orientations"],
                pixels_per_cell=hog_params["pixels_per_cell"],
                cells_per_block=hog_params["cells_per_block"],
                block_norm=hog_params["block_norm"]
            )

            features = features.reshape(1, -1)

            probabilities = model.predict_proba(features)[0]

            pneumonia_probability = probabilities[1]

            if pneumonia_probability >= threshold:
                prediction = "PNEUMONIA"
            else:
                prediction = "NORMAL"

        st.subheader("Prediction Result")

        if prediction == "PNEUMONIA":
            st.error("Prediction: PNEUMONIA")
        else:
            st.success("Prediction: NORMAL")

        st.write(
            f"Normal Probability: {probabilities[0] * 100:.2f}%"
        )

        st.write(
            f"Pneumonia Probability: {probabilities[1] * 100:.2f}%"
        )

        st.caption(f"Decision Threshold: {threshold:.2f}")

st.divider()

st.caption(
    "Educational Pattern Recognition Project. "
    "This application is not intended for medical diagnosis."
)
