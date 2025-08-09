import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

x_train = x_train.reshape((-1, 28, 28, 1)).astype("float32") / 255.0
x_test = x_test.reshape((-1, 28, 28, 1)).astype("float32") / 255.0

datagen = ImageDataGenerator(
    rotation_range=10,       
    width_shift_range=0.1,    
    height_shift_range=0.1,   
    zoom_range=0.1            
)


datagen.fit(x_train)

def build_model():
    return  models.Sequential([
        layers.Flatten(input_shape=(28, 28)),
        layers.Dense(128, activation='leaky_relu'),
        layers.Dense(128, activation='relu'),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
            ])


model_adam = build_model()
model_adam.compile(optimizer='adam', 
                   loss='sparse_categorical_crossentropy', 
                   metrics=['accuracy'])
print("Training with Adam optimizer...")
model_adam.fit(x_train, y_train, epochs=10, verbose=1)
test_loss_adam, test_acc_adam = model_adam.evaluate(x_test, y_test, verbose=0)


model_rms = build_model()
model_rms.compile(optimizer='rmsprop', 
                  loss='sparse_categorical_crossentropy', 
                  metrics=['accuracy'])
print("\nTraining with RMSProp optimizer...")
model_rms.fit(x_train, y_train, epochs=10, verbose=1)
test_loss_rms, test_acc_rms = model_rms.evaluate(x_test, y_test, verbose=0)


print("\n--- Accuracy Comparison ---")
print(f"Adam Test Accuracy   : {test_acc_adam:.4f}")
print(f"RMSProp Test Accuracy: {test_acc_rms:.4f}")
model_rms.fit(x_train, y_train, epochs=10)
test_loss, test_acc = model_rms.evaluate(x_test, y_test)
print(f"Test accuracy: {test_acc}")

predictions = model_rms.predict(x_test)



for i in range(10):
    plt.imshow(x_test[i], cmap=plt.cm.binary)
    plt.title(f"Predicted: {predictions[i].argmax()} | Actual: {y_test[i]}")
    plt.show()


#plt.imshow(x_test[0], cmap=plt.cm.binary)
#plt.title(f"Predicted: {predictions[0].argmax()}")
#plt.show()