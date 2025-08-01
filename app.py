import streamlit as st
from PIL import Image
import torch
import os
import base64
import time
from streamlit_lottie import st_lottie
from utils import load_model, predict_image, load_lottie
import gc
from utils import create_pdf

# -------------------- Configuration --------------------
st.set_page_config(
    page_title="🌸 Florets - AI Flower Classifier",
    layout="centered",
    initial_sidebar_state="expanded"
)

# -------------------- Assets --------------------
ASSETS_PATH = "assets"
LOGO_PATH = os.path.join(ASSETS_PATH, "logo.png")
BG_PATH = os.path.join(ASSETS_PATH, "background.jpg")
LOTTIE_LOADING = os.path.join(ASSETS_PATH, "loading.json")

# -------------------- Theme Toggle --------------------
theme = st.sidebar.radio("🌗 Theme", ["Light", "Dark"])
if theme == "Dark":
    st.markdown(
        """
        <style>
        .stApp { background-color: #1e1e1e; color: white; }
        .css-1d391kg { color: white; }
        </style>
        """, unsafe_allow_html=True)
else:
    st.markdown(
        """
        <style>
        .stApp { background-color: #fdfdfd; color: black; }
        </style>
        """, unsafe_allow_html=True)

# -------------------- Logo and Header --------------------
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    if os.path.exists(LOGO_PATH):
        st.image(LOGO_PATH, width=150)

st.markdown("<h1 style='text-align:center;'>🌼 Florets: AI Flower Classifier</h1>", unsafe_allow_html=True)
st.markdown("Upload or capture a flower image, and let the AI classify it.")

# -------------------- Load Model --------------------
model_path = "flower_model.pth"
class_names = torch.load("class_names.pth")
model = load_model(model_path, num_classes=len(class_names))

# -------------------- Prediction History --------------------
if "history" not in st.session_state:
    st.session_state.history = []

# -------------------- Image Upload or Camera --------------------
image = None
st.subheader("📷 Choose Input Method")
option = st.radio("Select input:", ["Upload", "Camera"])
if option == "Upload":
    uploaded_file = st.file_uploader("Upload flower image", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
elif option == "Camera":
    camera_file = st.camera_input("Capture flower image")
    if camera_file:
        image = Image.open(camera_file).convert("RGB")

# -------------------- Prediction and Animation --------------------

if image:
    st.image(image, caption="🖼️ Input Image", use_container_width=True)

    with st.spinner("Analyzing flower..."):
        st_lottie(load_lottie(LOTTIE_LOADING), speed=1, height=200, key="loading")

        time.sleep(2)  # simulate delay
        predicted_class, confidence, all_probs = predict_image(image, model, class_names)

        st.markdown(f"### ✅ Prediction: {predicted_class.title()}")
        st.markdown(f"**🔍 Confidence:** {confidence*100:.2f}%")

        st.subheader("📊 Class Probability Distribution")
        st.bar_chart(all_probs)

        # Descriptions
        flower_descriptions = {
            "rose": "🌹 The rose is a timeless symbol of love, beauty, and elegance. Known for its vibrant colors and fragrant petals, it is often associated with romance and affection. Roses are cultivated in a wide range of varieties across the globe. Each color carries a different meaning — red for love, yellow for friendship, and white for purity.",
            "daisy": "🌼 Daisies represent innocence, purity, and new beginnings. With their white petals and yellow centers, they are simple yet cheerful flowers that brighten gardens and bouquets. Daisies are often associated with childhood, honesty, and a fresh start, making them a popular choice in symbolic and decorative use.",
            "sunflower": "🌻 Sunflowers are known for their large, golden blooms and their unique ability to turn toward the sun — a phenomenon called heliotropism. They symbolize positivity, loyalty, and warmth. Beyond their beauty, sunflowers are cultivated for seeds, oil, and ornamental purposes, making them both useful and uplifting.",
            "dandelion": "🌾Dandelions are hardy, yellow-flowered plants often seen as weeds, but they hold symbolic meanings of resilience, hope, and transformation. Despite their simple appearance, every part of the plant has medicinal or nutritional value. Their seeds, carried by the wind, represent wishes and new beginnings.",
            "tulip": "🌷 Tulips are bright, cup-shaped flowers that bloom in the spring and symbolize perfect love and elegance. Originating from Central Asia and widely cultivated in the Netherlands, tulips come in many colors, each with its own meaning. They are admired for their simplicity, symmetry, and rich cultural history.",
        }
        desc = flower_descriptions.get(predicted_class.lower(), "No description available.")
        st.info(f"📝 **About {predicted_class.title()}:** {desc}")

        # Save prediction history
        st.session_state.history.append((image, predicted_class.title(), confidence))

        buffer = create_pdf(predicted_class.title(), confidence * 100, desc, image)
        st.download_button(
        label="📄 Download PDF Report",
        data=buffer,
        file_name="flower_prediction_report.pdf",
        mime="application/pdf"
        )
del image
gc.collect()

# -------------------- History --------------------
if st.session_state.history:
    st.subheader("🕘 Prediction History")
    for idx, (img, label, conf) in enumerate(reversed(st.session_state.history[-5:]), 1):
        with st.expander(f"🔍 Prediction #{len(st.session_state.history)-idx+1}: {label} ({conf*100:.1f}%)"):
            st.image(img, width=200, caption=f"{label} ({conf*100:.2f}%)")

# -------------------- Feedback --------------------
st.markdown("---")
st.subheader("💬 Feedback")
feedback = st.text_area("Your thoughts, suggestions, or anything else:")
if st.button("Submit Feedback"):
    if feedback.strip():
        with open("feedback.txt", "a", encoding="utf-8") as f:
            f.write(feedback.strip() + "\n")
        st.success("Thank you! 🌸 Your feedback was recorded.")
    else:
        st.warning("Please write something before submitting.")

# -------------------- Footer --------------------
st.markdown("---")
st.caption("🌸 Built with PyTorch & Streamlit | By a passionate AI engineer RASTOGIJI🚀")