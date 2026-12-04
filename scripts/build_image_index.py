# scripts/build_image_index.py
import os
import pickle
import numpy as np
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.applications.efficientnet import preprocess_input
from PIL import Image
from tqdm import tqdm
import json
import math

# Config - tune these for speed/quality
IMAGE_SIZE = (128, 128)   # use (224,224) for max quality, (128,128) faster
BATCH_SIZE = 64           # try 32/64/128 depending on RAM/CPU
MODELS_DIR = os.path.join("media", "models")
DATA_JSON = "data/dataset_final/image_recipe_pairs_with_paths.json"

os.makedirs(MODELS_DIR, exist_ok=True)

def make_encoder(image_size=IMAGE_SIZE):
    base = EfficientNetB0(include_top=False, input_shape=(*image_size,3), weights='imagenet')
    x = GlobalAveragePooling2D()(base.output)
    model = Model(inputs=base.input, outputs=x)
    return model

def load_items():
    if not os.path.exists(DATA_JSON):
        print("Data json not found:", DATA_JSON)
        return []
    data = json.load(open(DATA_JSON, 'r', encoding='utf-8'))
    # Only keep items with organized path
    items = [d for d in data if d.get('organized_image_path') and os.path.exists(d.get('organized_image_path'))]
    print("Indexed items:", len(items))
    return items

def load_and_preprocess(path, image_size=IMAGE_SIZE):
    try:
        img = Image.open(path).convert('RGB').resize(image_size)
        arr = np.array(img).astype('float32')
        arr = preprocess_input(arr)
        return arr
    except Exception as e:
        # If image fails, return None (will be skipped)
        print("Error loading:", path, e)
        return None

def batches(lst, batch_size):
    for i in range(0, len(lst), batch_size):
        yield lst[i:i+batch_size]

def main():
    items = load_items()
    if not items:
        return

    encoder = make_encoder()
    # Warm up once (optional) to load weights into memory/cache
    dummy = np.zeros((1, *IMAGE_SIZE, 3), dtype='float32')
    _ = encoder.predict(dummy, verbose=0)

    all_embeddings = []
    meta = []

    paths = [it['organized_image_path'] for it in items]
    total = len(paths)
    n_batches = math.ceil(total / BATCH_SIZE)
    print(f"Processing {total} images in {n_batches} batches (batch_size={BATCH_SIZE}, image_size={IMAGE_SIZE})")

    for batch_paths in tqdm(list(batches(paths, BATCH_SIZE)), desc="Batches"):
        # load batch to numpy array (skip missing)
        imgs = []
        valid_meta = []
        for p in batch_paths:
            arr = load_and_preprocess(p)
            if arr is None:
                continue
            imgs.append(arr)
            valid_meta.append(p)

        if not imgs:
            continue

        batch_array = np.stack(imgs, axis=0)  # shape (B, H, W, 3)
        # Single predict call for the batch
        vecs = encoder.predict(batch_array, verbose=0, batch_size=len(batch_array))
        # Append
        for i, v in enumerate(vecs):
            all_embeddings.append(v)
            # find corresponding item dict
            # meta entry will include path and the recipe fields
            p = valid_meta[i]
            # find original item (fast way: could index by path)
            # we'll search in items by path (small overhead)
            # (for large datasets you can build a dict path->item once)
            # build meta minimal info
            meta.append({
                'organized_image_path': p
            })

    if not all_embeddings:
        print("No embeddings computed.")
        return

    emb_arr = np.vstack(all_embeddings)
    # normalize
    norms = np.linalg.norm(emb_arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb_arr = emb_arr / norms

    emb_path = os.path.join(MODELS_DIR, "image_embeddings.npy")
    meta_path = os.path.join(MODELS_DIR, "image_index_meta.pkl")

    np.save(emb_path, emb_arr)
    with open(meta_path, 'wb') as f:
        pickle.dump(meta, f)

    print("Saved embeddings:", emb_arr.shape)
    print("Saved meta entries:", len(meta))
    print("Files written to", MODELS_DIR)

if __name__ == "__main__":
    main()
