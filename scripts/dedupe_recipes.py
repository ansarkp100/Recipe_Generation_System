# scripts/dedupe_recipes.py
import json, os, re
from collections import defaultdict

IN = "data/dataset_final/image_recipe_pairs_with_paths.json"
OUT = "data/dataset_final/image_recipe_pairs_dedup.json"

def normalize_key(title, ingredients):
    t = str(title).lower()
    t = re.sub(r'[^a-z0-9 ]',' ', t)
    t = re.sub(r'\s+',' ', t).strip()
    # ingredients list -> join first few tokens
    if isinstance(ingredients, list):
        ing = " ".join(ingredients[:5])
    else:
        ing = str(ingredients)
    ing = re.sub(r'[^a-z0-9 ]',' ', ing.lower())
    ing = re.sub(r'\s+',' ', ing).strip()
    key = (t[:60], ing[:60])
    return key

def main():
    if not os.path.exists(IN):
        print("Input not found:", IN)
        return
    data = json.load(open(IN,'r',encoding='utf-8'))
    groups = defaultdict(list)
    for d in data:
        key = normalize_key(d.get('title',''), d.get('ingredients',''))
        groups[key].append(d)

    out = []
    for key, items in groups.items():
        # pick first as representative, but collect multiple image paths
        rep = items[0].copy()
        images = [it.get('organized_image_path') for it in items if it.get('organized_image_path')]
        rep['images'] = images
        rep['merged_count'] = len(items)
        out.append(rep)

    json.dump(out, open(OUT,'w',encoding='utf-8'), indent=2, ensure_ascii=False)
    print("Deduped recipes saved to", OUT, "count:", len(out))

if __name__ == "__main__":
    main()
