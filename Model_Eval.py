import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Load model and class labels
model = tf.keras.models.load_model("trained_plant_disease_model.keras")
class_labels = np.load("class_labels.npy", allow_pickle=True).tolist()

# Validation Data
val_dir = "PlantVillage/train"  # Use same source as training with validation_split
img_size = (160, 160)  # Match training size

val_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.1)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=img_size,
    batch_size=32,
    class_mode="categorical",
    shuffle=False,
    subset="validation"
)

# Predictions
y_pred_probs = model.predict(val_generator, verbose=1)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = val_generator.classes

# Classification Report
print("\nClassification Report:\n")
report = classification_report(y_true, y_pred, target_names=class_labels, output_dict=True)

# Print per-class metrics
for class_name, metrics in report.items():
    if class_name not in ["accuracy", "macro avg", "weighted avg"]:
        print(f"Class: {class_name}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1-score']:.4f}\n")

# Macro and Weighted Average
print("Macro Average Scores:")
print(f"  Precision: {report['macro avg']['precision']:.4f}")
print(f"  Recall:    {report['macro avg']['recall']:.4f}")
print(f"  F1-Score:  {report['macro avg']['f1-score']:.4f}\n")

print("Weighted Average Scores:")
print(f"  Precision: {report['weighted avg']['precision']:.4f}")
print(f"  Recall:    {report['weighted avg']['recall']:.4f}")
print(f"  F1-Score:  {report['weighted avg']['f1-score']:.4f}\n")

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

plt.figure(figsize=(22, 18))
sns.heatmap(
    cm_normalized,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    xticklabels=class_labels,
    yticklabels=class_labels,
    cbar_kws={'label': 'Percentage'}
)
plt.title("Normalized Confusion Matrix", fontsize=18)
plt.xlabel("Predicted Label", fontsize=14)
plt.ylabel("True Label", fontsize=14)
plt.xticks(rotation=45, ha='right', fontsize=10)
plt.yticks(rotation=0, fontsize=10)
plt.tight_layout(rect=[0, 0.2, 1, 1])
plt.show()

# Training History
if os.path.exists("training_history.json"):
    with open("training_history.json", "r") as f:
        history = json.load(f)

    plt.figure(figsize=(14, 6))
    plt.subplot(1, 2, 1)
    plt.plot(history.get("accuracy", []), label="Train Accuracy")
    plt.plot(history.get("val_accuracy", []), label="Validation Accuracy")
    plt.title("Model Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history.get("loss", []), label="Train Loss")
    plt.plot(history.get("val_loss", []), label="Validation Loss")
    plt.title("Model Loss ")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()
else:
    print("\n❌ 'training_history.json' not found.")
# ... [existing imports and code] ...

# Classification Report
print("\nClassification Report:\n")
report = classification_report(y_true, y_pred, target_names=class_labels, output_dict=True)

# Print per-class metrics
for class_name, metrics in report.items():
    if class_name not in ["accuracy", "macro avg", "weighted avg"]:
        print(f"Class: {class_name}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1-score']:.4f}\n")

# Macro and Weighted Average
print("Macro Average Scores:")
print(f"  Precision: {report['macro avg']['precision']:.4f}")
print(f"  Recall:    {report['macro avg']['recall']:.4f}")
print(f"  F1-Score:  {report['macro avg']['f1-score']:.4f}\n")

print("Weighted Average Scores:")
print(f"  Precision: {report['weighted avg']['precision']:.4f}")
print(f"  Recall:    {report['weighted avg']['recall']:.4f}")
print(f"  F1-Score:  {report['weighted avg']['f1-score']:.4f}\n")

# ✅ Added: Overall accuracy
print("Overall Accuracy:")
print(f"  Accuracy:  {report['accuracy']:.4f}")  # ✅ This line shows the total accuracy

# ... [confusion matrix and training history plotting code] ...


print("\n✅ Model Evaluation Complete.")
