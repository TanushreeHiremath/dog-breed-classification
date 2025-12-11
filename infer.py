# infer.py
import argparse, os, numpy as np, json
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from feature_extract import build_feat_model
from data_prep import IMG_SIZE
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.inception_v3 import preprocess_input as inception_preprocess
from tensorflow.keras.applications.xception import preprocess_input as xception_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.inception_v3 import InceptionV3
from tensorflow.keras.applications.xception import Xception
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2

# try to import tabulate for pretty table output; fallback if not available
try:
    from tabulate import tabulate
    _HAS_TABULATE = True
except Exception:
    _HAS_TABULATE = False

def load_image(path, target_size=(224,224)):
    img = load_img(path, target_size=target_size)
    arr = img_to_array(img).astype("float32")
    return arr

def extract_features_for_image(arr):
    # arr shape (H,W,3)
    inp = np.expand_dims(arr, axis=0)
    inc_m = build_feat_model(InceptionV3, inception_preprocess, input_shape=IMG_SIZE)
    xcp_m = build_feat_model(Xception, xception_preprocess, input_shape=IMG_SIZE)
    mob_m = build_feat_model(MobileNetV2, mobilenet_preprocess, input_shape=IMG_SIZE)
    f1 = inc_m.predict(inp, verbose=0)
    f2 = xcp_m.predict(inp, verbose=0)
    f3 = mob_m.predict(inp, verbose=0)
    return np.concatenate([f1,f2,f3], axis=-1)

def print_table(labels_list, probs, topk):
    rows = []
    for i in topk:
        rows.append([labels_list[i], f"{probs[i]*100:.2f}%"])
    if _HAS_TABULATE:
        print("\nTop Predictions:\n")
        print(tabulate(rows, headers=["Breed", "Confidence"], tablefmt="grid"))
    else:
        # simple fallback table
        print("\nTop Predictions:\n")
        col1w = max(len(r[0]) for r in rows) + 2
        col2w = max(len(r[1]) for r in rows) + 2
        sep = "+" + "-"*col1w + "+" + "-"*col2w + "+"
        print(sep)
        print(f"| {'Breed'.ljust(col1w-1)}| {'Confidence'.ljust(col2w-1)}|")
        print(sep)
        for r in rows:
            print(f"| {r[0].ljust(col1w-1)}| {r[1].rjust(col2w-1)}|")
            print(sep)

def main(args):
    # load classifier and labels
    models_dir = os.path.join(os.path.dirname(__file__), "models")
    classifier_path = os.path.join(models_dir, "classifier_best.h5")
    if not os.path.exists(classifier_path):
        classifier_path = os.path.join(models_dir, "classifier_final.h5")
    if not os.path.exists(classifier_path):
        raise FileNotFoundError("Classifier model not found in models/. Run train.py first.")
    clf = load_model(classifier_path)
    labels = json.load(open(os.path.join(models_dir, "labels.json")))
    arr = load_image(args.img, target_size=(IMG_SIZE[0], IMG_SIZE[1]))
    final_feat = extract_features_for_image(arr)  # shape (1, D)
    probs = clf.predict(final_feat)[0]
    topk = np.argsort(probs)[-args.top:][::-1]
    print_table(labels, probs, topk)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--img", required=True, help="path to input image")
    parser.add_argument("--top", type=int, default=5, help="top-k predictions")
    args = parser.parse_args()
    main(args)
