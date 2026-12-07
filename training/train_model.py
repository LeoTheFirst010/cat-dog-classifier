import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from pathlib import Path
import matplotlib.pyplot as plt

# Dataset and model locations
ROOT = Path(__file__).resolve().parent
if not (ROOT / 'dataset').is_dir():
    ROOT = ROOT.parent

DATASET_DIR = ROOT / 'dataset'
MODEL_PATH = ROOT / 'model' / 'cat_dog_model.keras'
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 5


def main():
    # Load training and testing images
    train_dataset = keras.utils.image_dataset_from_directory(
        DATASET_DIR / 'train',
        class_names=['cats', 'dogs'],
        label_mode='binary',
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        seed=42
    )

    test_dataset = keras.utils.image_dataset_from_directory(
        DATASET_DIR / 'test',
        class_names=['cats', 'dogs'],
        label_mode='binary',
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Normalize pixel values to 0-1
    def normalize(images, labels):
        return tf.cast(images, tf.float32) / 255.0, labels

    train_dataset = train_dataset.map(normalize).prefetch(1)
    test_dataset = test_dataset.map(normalize).prefetch(1)

    # Build a lightweight CNN
    model = keras.Sequential([
        layers.Input(shape=(128, 128, 3)),
        layers.Conv2D(16, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.GlobalAveragePooling2D(),
        layers.Dense(64, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.summary()

    # Train and evaluate the model
    history = model.fit(train_dataset, epochs=EPOCHS)
    loss, accuracy = model.evaluate(test_dataset)
    print(f'Test accuracy: {accuracy:.2%}')
    print(f'Test loss: {loss:.4f}')

    # Save and reload the trained model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    loaded_model = keras.models.load_model(MODEL_PATH, compile=False)
    print(f'Model saved to: {MODEL_PATH}')

    # Verify the saved model with one cat and one dog image
    for class_name in ['cats', 'dogs']:
        image_path = next(
            p for p in (DATASET_DIR / 'test' / class_name).iterdir()
            if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
        )
        image = keras.utils.load_img(image_path, target_size=IMG_SIZE, interpolation='bilinear')
        image_array = keras.utils.img_to_array(image) / 255.0
        score = float(loaded_model.predict(image_array[None, ...], verbose=0)[0][0])
        label = 'Dog' if score > 0.5 else 'Cat'
        print(f'{image_path.name}: Expected {class_name}, predicted {label}')

    # Plot training accuracy and loss
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'])
    plt.title('Training Accuracy')
    plt.xlabel('Epoch')
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'])
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
