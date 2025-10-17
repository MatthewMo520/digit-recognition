import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

#Load the MNIST dataset
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

#seeing details of data
'''print(f"Training images: {X_train.shape}")
print(f"Training labels: {y_train.shape}")
print(f"Test images: {X_test.shape}")
print(f"Test labels: {y_test.shape}")

print("Example labels")
print(f"first 10 training labels: {y_train[:10]}")'''

print('Visualizing Sample Images')

plt.figure(figsize=(12, 3))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(X_train[i], cmap='gray')
    plt.title(f"Label: {y_train[i]}")
    plt.axis('off')

plt.tight_layout
plt.savefig('sample_images.png', dpi=150, bbox_inches='tight')
plt.show()

print("Sample image saved as 'sample_images.png'")

print("Image Details")
print(f"One image shape: {X_train[0].shape}")
print(f"Pixel values range: {X_train.min()} to {X_train.max()}")
print("First image as numbers (top-left corner): ")
print(np.array_str(X_train[0][:5, :5]))