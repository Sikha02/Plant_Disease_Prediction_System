import streamlit as st
import base64
import tensorflow as tf
import numpy as np

# ---- UTILS ----
def get_base64_image(image_path):
    with open(image_path, "rb") as img_file:
        b64_encoded = base64.b64encode(img_file.read()).decode()
    return f"data:image/jpg;base64,{b64_encoded}"

# ---- PAGE CONFIG ----
st.set_page_config(page_title="Plant Disease Recognition", layout="wide")

# ---- BACKGROUND IMAGE ----
bg_img = get_base64_image("home_page.jpg")
st.markdown(f"""
    <style>
    .stApp {{
        background-image: url("{bg_img}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;   
    }}
    .block-container {{
        padding-top: 2rem;
        background-color: transparent !important;
    }}
    button[kind="primary"] {{
        background-color: #228B22;
        color: white;
    }}
    </style>
""", unsafe_allow_html=True)

# ---- SESSION STATE PAGE TRACKER ----
if "page" not in st.session_state:
    st.session_state.page = "Home"

# ---- NAVBAR ----
st.markdown('<div class="navbar">', unsafe_allow_html=True)
col1, col2, col3 = st.columns(3)

with col1: 
    if st.button("🏠 Home"):
        st.session_state.page = "Home"

with col2:
    if st.button("📘 About"):
        st.session_state.page = "About"

with col3:
    if st.button("🌿 Disease Recognition"):
        st.session_state.page = "Disease Recognition"

st.markdown("</div>", unsafe_allow_html=True)

# ---- PAGE CONTENT ----
st.markdown('<div class="main-content">', unsafe_allow_html=True)

if st.session_state.page == "Home":
    st.header("Welcome to the Plant Disease Recognition System! 🌿🔍")
    st.markdown("""
    Our mission is to help in identifying plant diseases efficiently.
    Upload an image of a plant, and our system will analyze it to detect any signs of diseases.

    ### How It Works
    1. **Upload Image:** Go to the **Disease Recognition** section.
    2. **Analysis:** Our system will process the image using advanced algorithms.
    3. **Results:** View the results and recommendations.
    """)

elif st.session_state.page == "About":
    st.header("About Dataset")
    st.markdown("""
    #### Dataset Description
    This dataset is recreated using offline augmentation from the original dataset. It contains:
    - ~87K RGB images of healthy and diseased crop leaves
    - 38 classes
    - Training: 70,295 images  
    - Validation: 17,572 images  
    - Test: 33 images  
    """)

elif st.session_state.page == "Disease Recognition":
    st.header("Disease Recognition")

    disease_solutions = {
        "Pepper__bell___Bacterial_spot": {
        "mild": "Spray neem oil and avoid overhead watering.",
        "severe": "Use copper-based bactericide and remove affected leaves."
    },
    "Potato___Early_blight": {
        "mild": "Prune infected leaves and apply compost tea.",
        "severe": "Use chlorothalonil fungicide and rotate crops."
    },
    "Potato___Late_blight": {
        "mild": "Improve air circulation, apply baking soda spray.",
        "severe": "Destroy infected plants and apply copper fungicide."
    },
    "Tomato__Target_Spot": {
        "mild": "Spray diluted neem oil weekly.",
        "severe": "Use mancozeb-based fungicide. Ensure dry leaf surfaces."
    },
    "Tomato__Tomato_mosaic_virus": {
        "mild": "Remove symptomatic leaves and sanitize tools.",
        "severe": "Destroy infected plants and disinfect all tools and hands."
    },
    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "mild": "Use reflective mulch to deter whiteflies.",
        "severe": "Remove infected plants and control whiteflies with insecticidal soap."
    },
    "Tomato_Bacterial_spot": {
        "mild": "Use copper soap and reduce humidity.",
        "severe": "Apply copper bactericide and avoid handling wet plants."
    },
    "Tomato_Early_blight": {
        "mild": "Prune lower leaves and apply compost tea.",
        "severe": "Apply chlorothalonil or mancozeb fungicide."
    },
    "Tomato_Late_blight": {
        "mild": "Remove affected parts and spray with neem + baking soda.",
        "severe": "Apply fungicide (chlorothalonil) and destroy infected plants."
    },
    "Tomato_Leaf_Mold": {
        "mild": "Increase air flow and spray potassium bicarbonate.",
        "severe": "Use sulfur-based fungicides and avoid nighttime watering."
    },
    "Tomato_Septoria_leaf_spot": {
        "mild": "Remove spotted leaves and apply garlic extract spray.",
        "severe": "Apply chlorothalonil and ensure crop rotation."
    },
    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "mild": "Spray neem oil and introduce predatory mites.",
        "severe": "Apply insecticidal soap or miticide targeting spider mites."
    }
    }

    uploaded_file = st.file_uploader("Choose an Image:", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        if st.button("🔍 Predict"):
            try:
                model = tf.keras.models.load_model("trained_plant_disease_model.keras")
                class_names = np.load("class_labels.npy", allow_pickle=True).tolist()
                image = tf.keras.preprocessing.image.load_img(uploaded_file, target_size=(160, 160))
                input_arr = tf.keras.preprocessing.image.img_to_array(image) / 255.0
                input_arr = np.expand_dims(input_arr, axis=0)
                predictions = model.predict(input_arr)[0]
                predicted_index = np.argmax(predictions)
                predicted_class = class_names[predicted_index]
                predicted_confidence = predictions[predicted_index]

                healthy_classes = [cls for cls in class_names if "healthy" in cls.lower()]
                if predicted_class in healthy_classes:
                    healthy_conf = predicted_confidence
                    unhealthy_conf = 1 - predicted_confidence
                    status = "Healthy ✅"
                else:
                    healthy_conf = 1 - predicted_confidence
                    unhealthy_conf = predicted_confidence
                    status = "Disease Detected ❌"

                st.success(f"🦠 **Disease Name:** `{predicted_class}`")
                st.info(f"🧾 **Status:** {status}")
                st.write(f"📊 **Healthy Confidence:** `{healthy_conf * 100:.2f}%`")
                st.write(f"📊 **Unhealthy Confidence:** `{unhealthy_conf * 100:.2f}%`")

                solution_info = disease_solutions.get(predicted_class, None)
                if solution_info:
                    if predicted_confidence < 0.8:
                        solution = solution_info.get("mild", "Try natural remedies and improve crop care.")
                        st.success("🌿 **Suggested Organic Solution (Mild Case):**")
                    else:
                        solution = solution_info.get("severe", "Consider stronger treatment or expert advice.")
                        st.warning("💊 **Recommended Treatment (Severe Case):**")
                    st.markdown(f"🔎 `{solution}`")
                else:
                    st.info("ℹ️ No specific solution is available for this class.")

            except Exception as e:
                st.error(f"❌ Prediction Error: {str(e)}")

st.markdown('</div>', unsafe_allow_html=True)

# --- HIDE STREAMLIT STYLE ---
hide_st_style = """
            <style>
            #MainMenu {visibility: hidden;}
            footer {visibility: hidden;}
            header {visibility: hidden;}
            </style>
            """
st.markdown(hide_st_style, unsafe_allow_html=True)
