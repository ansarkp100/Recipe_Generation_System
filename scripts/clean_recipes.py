# scripts/clean_recipes.py
import pandas as pd
import re, json, os
from pathlib import Path

SRC_CSV = r"D:\ML Projects\Recipe_Generation\data\Food Ingredients and Recipe Dataset with Image Name Mapping.csv"
OUT_JSON = "data/processed/recipes.json"
os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)

def clean_text(s):
    if pd.isna(s): 
        return ""
    s = str(s).lower()
    s = re.sub(r'<[^>]+>', ' ', s)         # remove html
    s = re.sub(r'\u2019', "'", s)         # fancy quotes
    s = re.sub(r'\d+/\d+|\d+\.\d+|\d+', ' ', s)  # remove numbers/quantities
    s = re.sub(r'[^a-z0-9,\.\-\n ]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def split_ingredients_field(s):
    s = clean_text(s)
    parts = re.split(r'\n|;|\||,|\band\b', s)
    parts = [p.strip() for p in parts if p.strip()]
    return parts

def main():
    try:
        df = pd.read_csv(SRC_CSV, encoding='utf-8', engine='c')  # FIXED
        print("✅ CSV loaded:", SRC_CSV)
    except Exception as e:
        print("❌ Failed to load CSV:", e)
        return

    recipes = []
    for idx, row in df.iterrows():
        title = clean_text(row.get('Title') or row.get('title') or '')
        ingredients_raw = row.get('Ingredients') or row.get('ingredients','')
        instructions_raw = row.get('Instructions') or row.get('instructions','')

        ingredients = split_ingredients_field(ingredients_raw)
        instructions = clean_text(instructions_raw)

        recipes.append({
            'id': int(idx),
            'title': title,
            'ingredients': ingredients,
            'instructions': instructions
        })

    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(recipes, f, indent=2, ensure_ascii=False)

    print("Saved:", OUT_JSON, "count:", len(recipes))

if __name__ == "__main__":
    main()
