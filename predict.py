# predict.py

import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image

# Load model and class labels
model = tf.keras.models.load_model("trained_plant_disease_model.keras")
class_labels = np.load("class_labels.npy", allow_pickle=True).tolist()

# Automatically get model input size
img_size = model.input_shape[1:3]

# ---- DISEASE REMEDY DICTIONARY (class names with correct ___ format) ----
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

def predict_health(image_path):
    if not os.path.exists(image_path):
        print("❌ Image not found.")
        return None

    # Load and preprocess image
    img = image.load_img(image_path, target_size=img_size)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    pred_probs = model.predict(img_array)
    pred_class = np.argmax(pred_probs, axis=1)[0]
    pred_class_name = class_labels[pred_class]
    pred_confidence = np.max(pred_probs)

    if "healthy" in pred_class_name.lower():
        healthy_ratio = pred_confidence
        diseased_ratio = 1 - pred_confidence
        remedy_text = " Plant is healthy. Maintain good care and monitor regularly."
    else:
        healthy_ratio = 1 - pred_confidence
        diseased_ratio = pred_confidence

        solution_info = disease_solutions.get(pred_class_name, None)
        if solution_info:
            remedy_text = "Remedy: " + solution_info.get("severe" if pred_confidence >= 0.8 else "mild")
        else:
            remedy_text = " No remedy information available for this disease."

    text_str = (
        f"Prediction: {pred_class_name}\n"
        f"Healthy: {healthy_ratio*100:.2f}%\n"
        f"Diseased: {diseased_ratio*100:.2f}%\n"
        f"{remedy_text}"
    )

    fig, ax = plt.subplots(figsize=(6, 6))
    img_display = image.load_img(image_path)
    ax.imshow(img_display)
    ax.axis('off')
    plt.text(0.5, -0.12, text_str, fontsize=12, color='black',
             ha='center', transform=ax.transAxes, bbox=dict(facecolor='white', alpha=0.8))
    plt.tight_layout()
    plt.show()

    return {
        "disease_name": pred_class_name,
        "healthy_ratio": healthy_ratio,
        "diseased_ratio": diseased_ratio
    }

# Test
image_path = r"PlantVillage\val\Tomato_Late_blight\0b33d7a7-d017-4857-845a-874a004ccd26___RS_Late.B 4970.JPG"
ratios = predict_health(image_path)

if ratios:
    print(f"Prediction: {ratios['disease_name']}")
    print(f"Healthy Ratio: {ratios['healthy_ratio']*100:.2f}%")
    print(f"Diseased Ratio: {ratios['diseased_ratio']*100:.2f}%")
