import tensorflow as tf
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

AUTOTUNE = tf.data.AUTOTUNE

def preprocess_image(path, label, img_size=(299,299)):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, img_size)
    img = tf.keras.applications.xception.preprocess_input(img)
    return img, label

def build_dataset(csv_path, batch_size=32, img_size=(299,299), shuffle=True):
    df = pd.read_csv(csv_path)
    paths = df['path'].astype(str).values
    labels = df['label'].astype('float32').values
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(lambda p, l: tf.py_function(func=lambda pp, ll: (preprocess_image(pp, ll, img_size)), inp=[p, l], Tout=(tf.float32, tf.float32)),
                num_parallel_calls=AUTOTUNE)
    # py_function returns tensors but shapes are unknown; set shapes
    def set_shapes(img, label):
        img.set_shape(img_size + (3,))
        label.set_shape(())
        return img, label
    ds = ds.map(set_shapes, num_parallel_calls=AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(2048)
    ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    return ds, len(df)
