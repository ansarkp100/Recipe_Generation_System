# scripts/diag_index_embeddings.py
import os, pickle, numpy as np, json
from PIL import Image
from tensorflow.keras.applications.efficientnet import preprocess_input, EfficientNetB0
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import img_to_array

# Paths - adjust if necessary
MODELS_DIR = os.path.join("media","models")
EMB_PATH = os.path.join(MODELS_DIR, "image_embeddings.npy")
META_PATH = os.path.join(MODELS_DIR, "image_index_meta.pkl")
DATA_JSON = "data/dataset_final/image_recipe_pairs_with_paths.json"

IMAGE_SIZE = (128,128)   # must match what you used for build_image_index.py. If you used 224 there, set (224,224)
NUM_CHECK = 200          # number of images to recompute/check (first N)

def make_encoder(image_size=IMAGE_SIZE):
    base = EfficientNetB0(include_top=False, input_shape=(*image_size,3), weights='imagenet')
    x = GlobalAveragePooling2D()(base.output)
    model = Model(inputs=base.input, outputs=x)
    return model

def preprocess_image(path, image_size=IMAGE_SIZE):
    img = Image.open(path).convert('RGB').resize(image_size)
    arr = img_to_array(img).astype('float32')
    arr = preprocess_input(arr)
    return arr

def main():
    if not os.path.exists(EMB_PATH) or not os.path.exists(META_PATH):
        print("ERROR: embeddings or meta missing. Run scripts/build_image_index.py first.")
        return
    emb = np.load(EMB_PATH)           # shape (N,D)
    with open(META_PATH,'rb') as f:
        meta = pickle.load(f)         # list of dicts with 'organized_image_path' hopefully

    print("Loaded embeddings:", emb.shape, "meta:", len(meta))

    # 1) self-similarity of stored embeddings (should be exactly 1 after normalization)
    norms = np.linalg.norm(emb, axis=1)
    print("Stored embeddings norm stats -> min:", norms.min(), "max:", norms.max(), "mean:", norms.mean())

    # 2) check dot product of each stored embedding with itself (should be 1)
    dots = np.sum(emb * emb, axis=1)
    print("dot(stored, stored) stats -> min:", dots.min(), "max:", dots.max(), "mean:", dots.mean())

    # 3) recompute embeddings with fresh encoder for first NUM_CHECK images and compare
    encoder = make_encoder()
    # warmup
    _ = encoder.predict(np.zeros((1, *IMAGE_SIZE, 3), dtype='float32'), verbose=0)

    recomputed = []
    recomputed_paths = []
    count = min(NUM_CHECK, len(meta))
    print(f"Recomputing embeddings for first {count} images to compare...")
    for i in range(count):
        path = meta[i].get('organized_image_path') or meta[i].get('image_path') or None
        if not path or not os.path.exists(path):
            # try dataset fallback
            continue
        try:
            arr = preprocess_image(path)
            vec = encoder.predict(np.expand_dims(arr, axis=0), verbose=0)[0]
            # normalize vec
            vec = vec / (np.linalg.norm(vec) + 1e-9)
            recomputed.append(vec)
            recomputed_paths.append(path)
        except Exception as e:
            print("Warning loading/recomputing for", path, e)
            continue

    if len(recomputed) == 0:
        print("No recomputed embeddings (maybe image paths missing).")
        return

    recomputed = np.vstack(recomputed)
    stored_subset = []
    for p in recomputed_paths:
        # find index in meta
        idx = None
        for j, m in enumerate(meta):
            if os.path.abspath(m.get('organized_image_path','')) == os.path.abspath(p):
                idx = j
                break
        if idx is None:
            stored_subset.append(None)
        else:
            stored_subset.append(emb[idx])

    # compute cosine similarity between stored_subset and recomputed
    sims = []
    bad_cases = []
    for j, s in enumerate(stored_subset):
        if s is None:
            sims.append(None)
            bad_cases.append((recomputed_paths[j], None, "no stored embedding found"))
            continue
        rec = recomputed[j]
        # ensure normalized
        s_norm = s / (np.linalg.norm(s) + 1e-9)
        rec_norm = rec / (np.linalg.norm(rec) + 1e-9)
        sim = float(np.dot(s_norm, rec_norm))
        sims.append(sim)
        if sim < 0.95:
            bad_cases.append((recomputed_paths[j], sim, "low_sim"))

    valid_sims = [x for x in sims if x is not None]
    print("Recomputed vs stored similarity (first {}): count={}, mean={:.4f}, min={:.4f}, max={:.4f}".format(
        len(recomputed), len(valid_sims), np.mean(valid_sims), np.min(valid_sims), np.max(valid_sims)
    ))

    if bad_cases:
        print("\nLow-similarity or missing cases (showing up to 10):")
        for i, case in enumerate(bad_cases[:10]):
            print(i+1, case)

    # 4) quick nearest-neighbor check for first 50: check if stored index's own vector is highest
    print("\nQuick nearest-neighbor self-check for first 50 recomputed images:")
    emb_index = emb
    for j, p in enumerate(recomputed_paths[:50]):
        # find stored idx
        idx = None
        for k,m in enumerate(meta):
            if os.path.abspath(m.get('organized_image_path','')) == os.path.abspath(p):
                idx = k
                break
        if idx is None:
            print(j+1, "path not in meta:", p)
            continue
        rec = recomputed[j]
        sims_all = np.dot(emb_index, rec)
        best = int(np.argmax(sims_all))
        score = float(sims_all[best])
        self_score = float(sims_all[idx])
        print(f"{j+1}. best_idx={best} (score={score:.4f}), gt_idx={idx} (self_score={self_score:.4f}), path={os.path.basename(p)}")
        if best != idx:
            # show top-3 indices and their paths
            top3 = np.argsort(-sims_all)[:3]
            print("   top3:", [(t, os.path.basename(meta[t].get('organized_image_path','')), float(sims_all[t])) for t in top3])

if __name__ == "__main__":
    main()
