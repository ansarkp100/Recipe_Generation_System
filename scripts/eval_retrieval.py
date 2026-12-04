# scripts/eval_retrieval.py
import os
import json
import pickle
import math
import numpy as np
from PIL import Image
from tensorflow.keras.applications.efficientnet import preprocess_input, EfficientNetB0
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import img_to_array
from tqdm import tqdm

# Paths (adjust if needed)
DATA_JSON = "data/dataset_final/image_recipe_pairs_with_paths.json"
MODELS_DIR = os.path.join("media", "models")
EMB_PATH = os.path.join(MODELS_DIR, "image_embeddings.npy")
META_PATH = os.path.join(MODELS_DIR, "image_index_meta.pkl")

# Config
IMAGE_SIZE = (128, 128)   # must match the encoder size used when building index (use 224 if you built with 224)
BATCH_SIZE = 64

def make_encoder(image_size=IMAGE_SIZE):
    base = EfficientNetB0(include_top=False, input_shape=(*image_size, 3), weights='imagenet')
    x = GlobalAveragePooling2D()(base.output)
    model = Model(inputs=base.input, outputs=x)
    return model

def load_index():
    if not os.path.exists(EMB_PATH) or not os.path.exists(META_PATH):
        raise FileNotFoundError("Embeddings/meta not found. Run scripts/build_image_index.py first.")
    emb = np.load(EMB_PATH)
    with open(META_PATH, 'rb') as f:
        meta = pickle.load(f)
    # ensure normalized
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb = emb / norms
    return emb, meta

def preprocess_image(path, image_size=IMAGE_SIZE):
    img = Image.open(path).convert('RGB').resize(image_size)
    arr = img_to_array(img).astype('float32')
    arr = preprocess_input(arr)
    return arr

def batches(lst, batch_size):
    for i in range(0, len(lst), batch_size):
        yield lst[i:i + batch_size]

def find_meta_index_for_path(meta, path):
    # meta entries may only contain 'organized_image_path' or minimal info
    for i, m in enumerate(meta):
        if os.path.abspath(m.get('organized_image_path', '')) == os.path.abspath(path):
            return i
    return None

def main():
    # load resources
    try:
        emb_index, meta = load_index()
    except Exception as e:
        print("Error loading index:", e)
        return

    if not os.path.exists(DATA_JSON):
        print("Dataset JSON missing:", DATA_JSON)
        return

    dataset = json.load(open(DATA_JSON, 'r', encoding='utf-8'))
    # filter dataset to items with valid organized_image_path
    items = [d for d in dataset if d.get('organized_image_path') and os.path.exists(d.get('organized_image_path'))]
    if not items:
        print("No items with organized_image_path found in dataset.")
        return

    encoder = make_encoder()
    # warmup
    _ = encoder.predict(np.zeros((1, *IMAGE_SIZE, 3), dtype='float32'), verbose=0)

    results = {1: 0, 3: 0, 5: 0}
    total = 0

    # We'll compute embeddings for the dataset images in batches to avoid repeated single predicts
    image_paths = [it['organized_image_path'] for it in items]

    for batch_paths in tqdm(list(batches(image_paths, BATCH_SIZE)), desc="Encoding batches"):
        imgs = []
        valid_paths = []
        for p in batch_paths:
            try:
                arr = preprocess_image(p)
            except Exception as e:
                print("Warning: failed to load", p, e)
                continue
            imgs.append(arr)
            valid_paths.append(p)

        if not imgs:
            continue

        batch_array = np.stack(imgs, axis=0)
        vecs = encoder.predict(batch_array, verbose=0, batch_size=len(batch_array))

        for i, vec in enumerate(vecs):
            vec = vec / (np.linalg.norm(vec) + 1e-9)
            sims = np.dot(emb_index, vec)         # (N,)
            ranked = np.argsort(-sims)           # descending
            p = valid_paths[i]
            gt = find_meta_index_for_path(meta, p)
            if gt is None:
                continue
            total += 1
            for k in (1, 3, 5):
                if gt in ranked[:k]:
                    results[k] += 1

    if total == 0:
        print("No items evaluated.")
        return

    print("Evaluated:", total)
    for k in (1, 3, 5):
        print(f"Top-{k}: {results[k]}/{total} = {results[k] / total:.4f}")

if __name__ == "__main__":
    main()
