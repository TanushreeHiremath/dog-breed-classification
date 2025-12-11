# feature_extract.py
import os, math, numpy as np
from tqdm import tqdm
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.layers import Input, GlobalAveragePooling2D, Lambda
from tensorflow.keras.models import Model
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input as inception_preprocess
from tensorflow.keras.applications.xception import Xception, preprocess_input as xception_preprocess
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input as mobilenet_preprocess
from data_prep import TRAIN_DIR, FEATURES_DIR, IMG_SIZE, BATCH_SIZE, load_labels
import json

def list_train_files():
    df, breeds, class_to_num, num_to_class = load_labels()
    ids = df['id'].values
    labels = [class_to_num[b] for b in df['breed'].values]
    filepaths = [os.path.join(TRAIN_DIR, f"{i}.jpg") for i in ids]
    return filepaths, np.array(labels), breeds

def build_feat_model(base_class, preprocess_fn, input_shape=IMG_SIZE):
    inp = Input(shape=input_shape)
    x = Lambda(preprocess_fn)(inp)
    base = base_class(weights='imagenet', include_top=False, input_shape=input_shape)
    x = base(x)
    x = GlobalAveragePooling2D()(x)
    model = Model(inputs=inp, outputs=x)
    model.trainable = False
    return model

def batch_generator(filepaths, batch_size, target_size=(224,224)):
    n = len(filepaths)
    for i in range(0, n, batch_size):
        batch_paths = filepaths[i:i+batch_size]
        batch = []
        for p in batch_paths:
            img = load_img(p, target_size=target_size)
            arr = img_to_array(img).astype("float32")
            batch.append(arr)
        yield np.array(batch)

def extract_and_save(model, filepaths, out_path, batch_size=BATCH_SIZE):
    n = len(filepaths)
    feat_list = []
    for batch in tqdm(batch_generator(filepaths, batch_size, target_size=(IMG_SIZE[0],IMG_SIZE[1])), total=math.ceil(n/batch_size)):
        feats = model.predict(batch, verbose=0)
        feat_list.append(feats)
    feats = np.vstack(feat_list)
    np.save(out_path, feats)
    print("Saved features:", out_path, feats.shape)
    return feats.shape

def main():
    filepaths, labels, breeds = list_train_files()
    # save labels array (one integer per image) and breeds list
    np.save(os.path.join(FEATURES_DIR, "labels.npy"), labels)
    json.dump(breeds, open(os.path.join(FEATURES_DIR, "breeds.json"), "w"))
    # build models & extract
    inc_m = build_feat_model(InceptionV3, inception_preprocess)
    extract_and_save(inc_m, filepaths, os.path.join(FEATURES_DIR, "inception.npy"))
    xcp_m = build_feat_model(Xception, xception_preprocess)
    extract_and_save(xcp_m, filepaths, os.path.join(FEATURES_DIR, "xception.npy"))
    mob_m = build_feat_model(MobileNetV2, mobilenet_preprocess)
    extract_and_save(mob_m, filepaths, os.path.join(FEATURES_DIR, "mobilenet.npy"))
    # concatenate
    a = np.load(os.path.join(FEATURES_DIR, "inception.npy"))
    b = np.load(os.path.join(FEATURES_DIR, "xception.npy"))
    c = np.load(os.path.join(FEATURES_DIR, "mobilenet.npy"))
    final = np.concatenate([a,b,c], axis=-1)
    np.save(os.path.join(FEATURES_DIR, "final_features.npy"), final)
    print("Saved final features:", final.shape)

if __name__ == "__main__":
    main()
