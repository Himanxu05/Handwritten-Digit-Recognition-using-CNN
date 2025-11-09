import argparse
import numpy as np
import matplotlib.pyplot as plt
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(0)
tf.config.threading.set_inter_op_parallelism_threads(0)


from tensorflow import keras




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--index", type=int, default=0, help="image index from test set")
    parser.add_argument("--out", type=str, default="outputs/feature_maps.png")
    args = parser.parse_args()


    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_test = x_test.astype("float32") / 255.0
    x_test = np.expand_dims(x_test, -1)


    model = keras.models.load_model(args.model)
# first conv layer output
    conv_layer = next(l for l in model.layers if isinstance(l, keras.layers.Conv2D))
    feature_model = keras.Model(inputs=model.inputs, outputs=conv_layer.output)
    fmap = feature_model.predict(x_test[[args.index]], verbose=0)[0] # H x W x C


# plot first 16 maps
    n = min(16, fmap.shape[-1])
    cols = 4
    rows = int(np.ceil(n / cols))
    plt.figure(figsize=(cols * 2.5, rows * 2.5))
    for i in range(n):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(fmap[:, :, i], cmap="viridis")
        plt.axis("off")
        plt.title(f"Map {i}")
        plt.tight_layout()
        plt.savefig(args.out, bbox_inches="tight")
        plt.close()

if __name__ == "__main__":
    main()