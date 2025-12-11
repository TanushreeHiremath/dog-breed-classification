# data_prep.py
import os, json
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")
LABELS_CSV = os.path.join(DATA_DIR, "labels.csv")
FEATURES_DIR = os.path.join(os.path.dirname(__file__), "features")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

IMG_SIZE = (224, 224, 3)
BATCH_SIZE = 32

os.makedirs(FEATURES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

def load_labels():
    df = pd.read_csv(LABELS_CSV)
    breeds = sorted(df['breed'].unique())
    class_to_num = {b:i for i,b in enumerate(breeds)}
    num_to_class = {i:b for b,i in class_to_num.items()}
    return df, breeds, class_to_num, num_to_class

def save_label_mapping(breeds, out_path=None):
    if out_path is None:
        out_path = os.path.join(MODELS_DIR, "labels.json")
    with open(out_path, "w") as f:
        json.dump(breeds, f)
    print("Saved label list to:", out_path)
    return out_path

if __name__ == "__main__":
    df, breeds, class_to_num, num_to_class = load_labels()
    print("Found", len(df), "train rows and", len(breeds), "breeds")
    save_label_mapping(breeds)
