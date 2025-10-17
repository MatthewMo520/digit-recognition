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

#visualizing some sample images
'''plt.figure(figsize=(12, 3))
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
print(np.array_str(X_train[0][:5, :5]))'''

#----Normalizing and Reshaping Data----#

#convert pixel values from 0-255 to 0-1
X_train_normalized = X_train / 255.0
X_test_normalized = X_test / 255.0

print(f"Before normalization: min={X_train.min()}, max={X_train.max()}")
print(f"After normalization: min={X_train_normalized.min()}, max={X_train_normalized.max()}")

#Reshape data for neural network
#from (28, 28) to (28, 28, 1) adding a channel dimension
X_train_reshaped = X_train_normalized.reshape((-1, 28, 28, 1))
X_test_reshaped = X_test_normalized.reshape((-1, 28, 28, 1))

print(f"Reshaped training data: {X_train_reshaped.shape}")
print(f"Reshaped test data: {X_test_reshaped.shape}")

print("Data preprocessing completed.")