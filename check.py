import os

train_path = "PlantVillage/train"
val_path = "PlantVillage/val"

train_classes = {d for d in os.listdir(train_path) if os.path.isdir(os.path.join(train_path, d)) and d not in ["train", "val"]}
val_classes = {d for d in os.listdir(val_path) if os.path.isdir(os.path.join(val_path, d)) and d not in ["train", "val"]}

print("Train classes:", train_classes)
print("Validation classes:", val_classes)

missing_classes = train_classes - val_classes
if missing_classes:
    print(f" Missing in Validation: {missing_classes}")
else:
    print(" No missing classes in validation set.")
