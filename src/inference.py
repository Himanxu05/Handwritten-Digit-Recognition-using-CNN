import argparse
import numpy as np
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(0)
tf.config.threading.set_inter_op_parallelism_threads(0)

from tensorflow import keras
from PIL import Image




def load_image(path):
    img = Image.open(path).convert("L").resize((28, 28))
    arr = np.array(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=(0, -1))
    return arr




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-path", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()


    model = keras.models.load_model(args.model)
    x = load_image(args.image_path)
    probs = model.predict(x, verbose=0)[0]
    pred = int(np.argmax(probs))
    print({"pred": pred, "probs": probs.tolist()})




if __name__ == "__main__":
    main()