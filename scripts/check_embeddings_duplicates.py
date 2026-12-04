# scripts/check_embeddings_duplicates.py
import os, pickle, numpy as np
from collections import defaultdict

MODELS_DIR = os.path.join("media","models")
EMB_PATH = os.path.join(MODELS_DIR, "image_embeddings.npy")
META_PATH = os.path.join(MODELS_DIR, "image_index_meta.pkl")

def main():
    if not os.path.exists(EMB_PATH) or not os.path.exists(META_PATH):
        print("Embeddings or meta not found. Run scripts/build_image_index.py first.")
        return

    emb = np.load(EMB_PATH)   # shape (N, D)
    with open(META_PATH, 'rb') as f:
        meta = pickle.load(f)

    n, d = emb.shape
    print(f"Loaded embeddings: {EMB_PATH} -> shape = ({n}, {d})")
    # Round to reasonable precision to detect near-identical rows
    rounded = np.round(emb, 6)
    # Convert rows to bytes to use as dict keys
    row_keys = [bytes(r) for r in rounded.view(np.uint8).reshape(n, -1)]
    groups = defaultdict(list)
    for idx, key in enumerate(row_keys):
        groups[key].append(idx)

    unique_count = len(groups)
    print(f"Unique rows (after rounding 1e-6): {unique_count}")
    dup_counts = [len(v) for v in groups.values() if len(v) > 1]
    total_duplicates = sum(c-1 for c in dup_counts)
    print(f"Total duplicate rows (count of repeated entries): {total_duplicates}")
    # Show top duplicate groups
    dup_groups = [v for v in groups.values() if len(v) > 1]
    dup_groups_sorted = sorted(dup_groups, key=lambda g: -len(g))
    print(f"Number of groups with duplicates: {len(dup_groups_sorted)}")
    show_n = min(10, len(dup_groups_sorted))
    if show_n == 0:
        print("No duplicate embedding rows detected (good).")
    else:
        print(f"\nShowing up to {show_n} largest duplicate groups (group_size -> sample indices & filenames):")
        for i, grp in enumerate(dup_groups_sorted[:show_n], 1):
            sizestr = len(grp)
            sample_idxs = grp[:6]
            sample_files = []
            for idx in sample_idxs:
                m = meta[idx] if idx < len(meta) else {}
                sample_files.append(m.get('organized_image_path', m.get('image_path','<no-path>')))
            print(f"{i}) group_size={sizestr} | sample indices={sample_idxs}")
            for sf in sample_files:
                print(f"    - {sf}")
    # show distribution of duplicate group sizes
    size_hist = {}
    for g in dup_groups_sorted:
        size_hist[len(g)] = size_hist.get(len(g), 0) + 1
    if size_hist:
        print("\nDuplicate group size distribution (size: count):")
        for size in sorted(size_hist.keys(), reverse=True):
            print(f"  {size}: {size_hist[size]}")
    print("\nDone.")

if __name__ == "__main__":
    main()
