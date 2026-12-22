import os
import streamlit as st
import numpy as np
import joblib
from PIL import Image
from skimage.feature import hog

# ==========================================
# Page Configuration
# ==========================================

st.set_page_config(
    page_title="Chest X-Ray Classification",
    page_icon="🩻",
    layout="centered"
)

# ==========================================
# Model Paths
# ==========================================

MODEL_PATH = "best_chest_xray_model.pkl"
KMEANS_PATH = "kmeans_chest_xray_model.pkl"

# ==========================================
# Load Classification Model
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

package = load_model()

model = package["model"]
threshold = package["threshold"]
IMG_SIZE = tuple(package["img_size"])
NORMALIZATION_FACTOR = package["normalization_factor"]
hog_params = package["hog_params"]

# ==========================================
# Load K-Means Model (Optional)
# ==========================================

@st.cache_resource
def load_kmeans_model():
    if os.path.exists(KMEANS_PATH):
        return joblib.load(KMEANS_PATH)
    return None

kmeans_package = load_kmeans_model()

# ==========================================
# App Title
# ==========================================

st.title("🩻 Chest X-Ray Recognition System")
st.write("Machine Learning Classification and K-Means Clustering")
st.divider()

st.info(
    "Upload a chest X-ray image to classify it as NORMAL or PNEUMONIA. "
    "The system can also show its K-Means cluster when the clustering "
    "model file is available."
)

# ==========================================
# Upload Image
# ==========================================

uploaded_file = st.file_uploader(
    "Upload Chest X-Ray Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Chest X-Ray",
            use_container_width=True
        )

        if st.button("Analyze Image", type="primary"):

            with st.spinner("Analyzing image..."):

                # ----------------------------------
                # Preprocessing
                # ----------------------------------

                img = image.convert("L")
                img = img.resize(
                    IMG_SIZE,
                    Image.Resampling.LANCZOS
                )

                image_array = np.array(img, dtype=np.float32)
                image_array /= NORMALIZATION_FACTOR

                # ----------------------------------
                # HOG Feature Extraction
                # ----------------------------------

                features = hog(
                    image_array,
                    orientations=hog_params["orientations"],
                    pixels_per_cell=hog_params["pixels_per_cell"],
                    cells_per_block=hog_params["cells_per_block"],
                    block_norm=hog_params["block_norm"]
                )

                features = features.reshape(1, -1)

                # ----------------------------------
                # Classification
                # ----------------------------------

                probabilities = model.predict_proba(features)[0]
                pneumonia_probability = probabilities[1]

                if pneumonia_probability >= threshold:
                    prediction = "PNEUMONIA"
                else:
                    prediction = "NORMAL"

                # ----------------------------------
                # K-Means Clustering (if available)
                # ----------------------------------

                cluster_prediction = None

                if kmeans_package is not None:
                    kmeans_model = kmeans_package["model"]
                    kmeans_scaler = kmeans_package["scaler"]

                    scaled_features = kmeans_scaler.transform(features)
                    cluster_prediction = int(
                        kmeans_model.predict(scaled_features)[0]
                    )

            # ======================================
            # Display Classification Result
            # ======================================

            st.subheader("Classification Result")

            if prediction == "PNEUMONIA":
                st.error("Prediction: PNEUMONIA")
            else:
                st.success("Prediction: NORMAL")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Normal Probability",
                    f"{probabilities[0] * 100:.2f}%"
                )

            with col2:
                st.metric(
                    "Pneumonia Probability",
                    f"{probabilities[1] * 100:.2f}%"
                )

            st.caption(f"Decision Threshold: {threshold:.2f}")

            # ======================================
            # Display K-Means Result
            # ======================================

            st.divider()
            st.subheader("K-Means Clustering Result")

            if cluster_prediction is not None:
                st.success(f"Assigned Cluster: {cluster_prediction}")
                st.caption(
                    "K-Means is an unsupervised algorithm. Cluster numbers "
                    "are identifiers only; Cluster 0 or Cluster 1 does not "
                    "automatically mean NORMAL or PNEUMONIA."
                )
            else:
                st.warning(
                    "K-Means model file was not found. Classification is "
                    "working, but clustering is not available yet. Add "
                    "'kmeans_chest_xray_model.pkl' to the app repository "
                    "to enable this section."
                )

    except Exception as e:
        st.error(f"Could not process this image: {e}")

# ==========================================
# Footer
# ==========================================

st.divider()

st.caption(
    "Educational Pattern Recognition Project. "
    "This application is not intended for medical diagnosis."
)
