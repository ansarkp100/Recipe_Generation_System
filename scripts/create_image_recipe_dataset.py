# scripts/create_image_recipe_dataset.py
import os, json, shutil, re
import pandas as pd
from pathlib import Path

RECIPES_JSON = "data/processed/recipes.json"
IMAGES_ROOT = r"D:\ML Projects\Recipe_Generation\data\Food Images\Food Images"
OUT_DIR = "data/dataset_final"
os.makedirs(OUT_DIR, exist_ok=True)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_recipes():
    if not os.path.exists(RECIPES_JSON):
        print("❌ recipes.json not found. Run scripts/clean_recipes.py first.")
        return []
    with open(RECIPES_JSON, 'r', encoding='utf-8') as f:
        return json.load(f)

def scan_images():
    files = []
    for root, dirs, fs in os.walk(IMAGES_ROOT):
        for file in fs:
            if file.lower().endswith(('.jpg','.jpeg','.png','.bmp','.webp')):
                files.append(os.path.join(root, file))
    print(f"Found {len(files)} image files under {IMAGES_ROOT}")
    return files

def match_by_filename_map(image_files):
    # map basename lower -> full path
    return {os.path.basename(p).lower(): p for p in image_files}

def create_dataset():
    recipes = load_recipes()
    if not recipes:
        return []

    image_files = scan_images()
    image_map = match_by_filename_map(image_files)

    dataset = []
    matched = 0
    for item in recipes:
        rid = item.get('id')
        title = item.get('title','')
        clean_title = clean_text(title)
        image_path = None

        # Try exact filename match by title (common pattern: filenames contain title words)
        # Try direct filename keys if CSV had Image_Name earlier
        # First: check common conventions
        possible_names = []
        # normalized title -> possible filename tokens
        tokens = clean_title.split()[:6]
        for t in tokens:
            if t:
                possible_names.append(t)

        # try find any image that contains all tokens progressively
        for key, full in image_map.items():
            key_no_ext = os.path.splitext(key)[0]
            clean_key = clean_text(key_no_ext)
            # exact token subset or substring
            if any(tok in clean_key for tok in possible_names):
                image_path = full
                break

        # fallback: use None (no image)
        if image_path:
            matched += 1

        dataset.append({
            'recipe_id': int(rid),
            'title': item.get('title',''),
            'ingredients': item.get('ingredients', []),
            'instructions': item.get('instructions',''),
            'image_path': image_path,
            'has_image': bool(image_path)
        })

    print(f"Matched images for {matched}/{len(dataset)} recipes")

    # organize matched images
    organized_dir = os.path.join(OUT_DIR, "organized_images")
    os.makedirs(organized_dir, exist_ok=True)
    copied = 0
    for d in dataset:
        if d['has_image'] and d['image_path'] and os.path.exists(d['image_path']):
            try:
                safe = "".join(c for c in d['title'] if c.isalnum() or c in (' ', '-', '_')).strip()[:50]
                ext = os.path.splitext(d['image_path'])[1].lower() or '.jpg'
                new_name = f"{d['recipe_id']}_{safe}{ext}"
                new_path = os.path.join(organized_dir, new_name)
                shutil.copy2(d['image_path'], new_path)
                d['organized_image_path'] = new_path
                copied += 1
            except Exception as e:
                print("Error copying:", e)
                d['organized_image_path'] = None
        else:
            d['organized_image_path'] = None

    out_json = os.path.join(OUT_DIR, "image_recipe_pairs_with_paths.json")
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print(f"Saved dataset with paths to {out_json}, copied images: {copied}")
    return dataset

if __name__ == "__main__":
    create_dataset()
