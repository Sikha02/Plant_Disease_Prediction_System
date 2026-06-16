import os
import shutil
import random

dataset_path = "PlantVillage"
output_path = "PlantVillage"  


train_ratio = 0.7
test_ratio = 0.15
val_ratio = 0.15

train_path = os.path.join(output_path, "train")
test_path = os.path.join(output_path, "test")
val_path = os.path.join(output_path, "val")

for path in [train_path, test_path, val_path]:
    os.makedirs(path, exist_ok=True)

for category in os.listdir(dataset_path):
    category_path = os.path.join(dataset_path, category)

    if not os.path.isdir(category_path) or category in ["train", "test", "val"]:
        continue

    for path in [train_path, test_path, val_path]:
        os.makedirs(os.path.join(path, category), exist_ok=True)

    images = os.listdir(category_path)
    random.shuffle(images)

    train_count = int(len(images) * train_ratio)
    test_count = int(len(images) * test_ratio)

    train_files = images[:train_count]
    test_files = images[train_count:train_count + test_count]
    val_files = images[train_count + test_count:]

    for file in train_files:
        shutil.move(os.path.join(category_path, file), os.path.join(train_path, category, file))
    for file in test_files:
        shutil.move(os.path.join(category_path, file), os.path.join(test_path, category, file))
    for file in val_files:
        shutil.move(os.path.join(category_path, file), os.path.join(val_path, category, file))

    os.rmdir(category_path)
print("Dataset successfully cleaned and split into train, test, and validation sets!")
