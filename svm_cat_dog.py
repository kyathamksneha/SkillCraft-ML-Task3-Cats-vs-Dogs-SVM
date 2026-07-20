import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

dataset_path = "kagglecatsanddogs_3367a/PetImages"

categories = ["Cat", "Dog"]

IMG_SIZE = 64
MAX_IMAGES_PER_CLASS = 1000

data = []
labels = []

print("Loading images...")

# ==========================
# Load Images
# ==========================

for category in categories:

    folder = os.path.join(dataset_path, category)
    label = categories.index(category)

    count = 0

    for img in os.listdir(folder):

        if count >= MAX_IMAGES_PER_CLASS:
            break

        try:

            img_path = os.path.join(folder, img)

            image = cv2.imread(img_path)

            if image is None:
                continue

            image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

            image = image.flatten()

            data.append(image)
            labels.append(label)

            count += 1

        except:
            continue

# ==========================
# Convert to NumPy
# ==========================

X = np.array(data)
y = np.array(labels)

print("Total Images Loaded:", len(X))

print("Cats :", np.sum(y == 0))
print("Dogs :", np.sum(y == 1))

# ==========================
# Split Dataset
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining SVM...")

# ==========================
# Train SVM
# ==========================


model = SVC(kernel='rbf', gamma='scale')

model.fit(X_train, y_train)

print("Training Completed!")

# ==========================
# Prediction
# ==========================

print("\nPredicting...")

predictions = model.predict(X_test)

# ==========================
# Evaluation
# ==========================

accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy : {:.2f}%".format(accuracy * 100))

print("\nClassification Report\n")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix\n")
print(confusion_matrix(y_test, predictions))

# ==========================
# Show Predictions
# ==========================

plt.figure(figsize=(12,5))

for i in range(5):

    plt.subplot(1,5,i+1)

    image = X_test[i].reshape(64,64,3)

    plt.imshow(cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_BGR2RGB))

    plt.title(categories[predictions[i]])

    plt.axis("off")

plt.tight_layout()

plt.show()