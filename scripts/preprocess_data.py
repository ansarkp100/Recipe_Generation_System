import pandas as pd
import os
import json
import shutil
from pathlib import Path
import requests
from PIL import Image
from io import BytesIO
import re

class DatasetPreprocessor:
    def __init__(self):
        # Update with your actual dataset path
        self.dataset_path = r"D:\ML Projects\Recipe_Generation\data\Food Ingredients and Recipe Dataset with Image Name Mapping.csv"
        self.data_dir = "data"
        self.processed_dir = os.path.join(self.data_dir, "processed")
        self.images_dir = os.path.join(self.processed_dir, "images")
        
        # Create directories
        os.makedirs(self.images_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
    
    def load_dataset(self):
        """Load and clean the dataset"""
        print("📥 Loading dataset...")
        df = pd.read_csv(self.dataset_path)
        print(f"✅ Loaded {len(df)} records")
        
        # Show column info
        print("\n📋 Dataset columns:")
        for col in df.columns:
            print(f"  - {col}: {df[col].dtype}")
        
        return df
    
    def clean_data(self, df):
        """Clean and prepare the data"""
        print("\n🧹 Cleaning data...")
        
        # Find image and recipe columns
        image_col = None
        title_col = None
        ingredients_col = None
        instructions_col = None
        
        for col in df.columns:
            col_lower = col.lower()
            if 'image' in col_lower:
                image_col = col
            elif 'title' in col_lower:
                title_col = col
            elif 'ingredient' in col_lower:
                ingredients_col = col
            elif 'instruction' in col_lower or 'direction' in col_lower:
                instructions_col = col
        
        print(f"📷 Image column: {image_col}")
        print(f"📝 Title column: {title_col}")
        print(f"🥕 Ingredients column: {ingredients_col}")
        print(f"👨‍🍳 Instructions column: {instructions_col}")
        
        # Create cleaned dataframe
        cleaned_data = []
        
        for idx, row in df.iterrows():
            try:
                # Extract data
                title = str(row[title_col]) if title_col and pd.notna(row.get(title_col)) else f"Recipe_{idx}"
                
                # Handle ingredients
                if ingredients_col and pd.notna(row.get(ingredients_col)):
                    ingredients = str(row[ingredients_col])
                    # Clean ingredients text
                    ingredients = re.sub(r'\[.*?\]', '', ingredients)  # Remove brackets
                    ingredients = re.sub(r'\s+', ' ', ingredients).strip()
                else:
                    ingredients = "Ingredients not available"
                
                # Handle instructions
                if instructions_col and pd.notna(row.get(instructions_col)):
                    instructions = str(row[instructions_col])
                    # Split into steps if needed
                    if 'step' in instructions.lower() or '\n' in instructions:
                        # Try to split by step numbers or newlines
                        instructions_list = re.split(r'\d+\.|\n', instructions)
                        instructions_list = [step.strip() for step in instructions_list if step.strip()]
                    else:
                        instructions_list = [instructions]
                else:
                    instructions_list = ["Instructions not available"]
                
                # Get image URL or path
                image_info = str(row[image_col]) if image_col and pd.notna(row.get(image_col)) else ""
                
                cleaned_data.append({
                    'id': idx,
                    'title': title,
                    'ingredients': ingredients,
                    'instructions': instructions_list,
                    'image_info': image_info,
                    'image_filename': f"{idx}.jpg" if image_info else None
                })
                
            except Exception as e:
                print(f"⚠️ Error processing row {idx}: {e}")
                continue
        
        print(f"✅ Cleaned {len(cleaned_data)} recipes")
        return cleaned_data
    
    def save_processed_data(self, cleaned_data):
        """Save cleaned data to JSON"""
        output_path = os.path.join(self.processed_dir, "recipes.json")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(cleaned_data, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Saved cleaned data to: {output_path}")
        
        # Also save a smaller sample for testing
        sample_path = os.path.join(self.processed_dir, "recipes_sample.json")
        with open(sample_path, 'w', encoding='utf-8') as f:
            json.dump(cleaned_data[:100], f, indent=2, ensure_ascii=False)
        
        print(f"💾 Saved sample data to: {sample_path}")
        
        return output_path
    
    def process(self):
        """Main processing pipeline"""
        df = self.load_dataset()
        cleaned_data = self.clean_data(df)
        self.save_processed_data(cleaned_data)
        
        # Print sample
        print("\n📝 Sample recipe:")
        if cleaned_data:
            sample = cleaned_data[0]
            print(f"Title: {sample['title']}")
            print(f"Ingredients: {sample['ingredients'][:100]}...")
            print(f"Instructions: {sample['instructions'][0][:100]}...")

if __name__ == "__main__":
    processor = DatasetPreprocessor()
    processor.process()