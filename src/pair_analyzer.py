
import cv2
import os

images = []

folder = "data/input"

for filename in os.listdir(folder):

    image = cv2.imread(os.path.join(folder, filename))

    if image is not None:
        images.append(image)

print("Number of images:", len(images))
