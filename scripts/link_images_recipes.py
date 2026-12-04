import pandas as pd
import os
import json
import shutil
import re
from pathlib import Path

class ImageRecipeLinker:
    def __init__(self):
        # Paths
        self.csv_path = r"D:\ML Projects\Recipe_Generation\data\Food Ingredients and Recipe Dataset with Image Name Mapping.csv"
        self.images_folder = r"D:\ML Projects\Recipe_Generation\data\Food Images\Food Images"
        self.output_dir = "data/linked_dataset"
        
        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)
        
    def load_data(self):
        """Load CSV data and explore image folder"""
        print("📥 Loading data...")
        
        # Load CSV
        try:
            # Try different encodings
            encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']
            df = None
            
            for encoding in encodings:
                try:
                    df = pd.read_csv(self.csv_path, encoding=encoding)
                    print(f"✅ CSV loaded with {encoding} encoding")
                    break
                except (UnicodeDecodeError, UnicodeError):
                    continue
            
            if df is None:
                # Last try without specifying encoding
                df = pd.read_csv(self.csv_path)
                print("✅ CSV loaded (auto-detected encoding)")
            
            print(f"📊 CSV shape: {df.shape}")
            print(f"📋 Columns: {list(df.columns)}")
            
            # Show first few rows
            print(f"\n📝 First 3 rows:")
            print(df.head(3).to_string())
            
        except Exception as e:
            print(f"❌ Error loading CSV: {e}")
            return None, []
        
        # Explore images folder
        print(f"\n📸 Exploring images folder: {self.images_folder}")
        
        if not os.path.exists(self.images_folder):
            print("❌ Images folder not found!")
            return df, []
        
        # Get all image files
        image_files = []
        for root, dirs, files in os.walk(self.images_folder):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
                    full_path = os.path.join(root, file)
                    image_files.append(full_path)
        
        print(f"📸 Found {len(image_files)} image files")
        
        # Show image folder structure
        print(f"\n📁 First 10 image files:")
        for i, img_path in enumerate(image_files[:10]):
            print(f"  {i+1}. {os.path.basename(img_path)}")
        
        return df, image_files
    
    def find_image_column(self, df):
        """Find which column contains image filenames"""
        print("\n🔍 Looking for image filename column...")
        
        # Based on your output, we have 'Image_Name' column
        if 'Image_Name' in df.columns:
            print(f"✅ Found 'Image_Name' column")
            
            # Check sample values
            sample_values = df['Image_Name'].dropna().head(5).astype(str).tolist()
            print(f"📷 Sample image names from CSV:")
            for i, val in enumerate(sample_values):
                print(f"  {i+1}. {val}")
            
            return 'Image_Name'
        
        # If not found, check other columns
        for col in df.columns:
            print(f"  Checking column: '{col}'")
            
            # Get sample values safely
            try:
                sample_values = df[col].dropna().head(5)
                if len(sample_values) > 0:
                    # Check if any value looks like an image filename
                    for val in sample_values:
                        val_str = str(val)
                        if any(val_str.lower().endswith(ext) for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']):
                            print(f"✅ Found image column: '{col}'")
                            print(f"  Sample: {val_str}")
                            return col
            except:
                continue
        
        print("❌ No image filename column found")
        return None
    
    def find_recipe_columns(self, df):
        """Find columns containing recipe data"""
        print("\n🔍 Looking for recipe columns...")
        
        recipe_info = {
            'title': None,
            'ingredients': None,
            'instructions': None
        }
        
        # Based on your output
        if 'Title' in df.columns:
            recipe_info['title'] = 'Title'
            print(f"✅ Title column: 'Title'")
        
        if 'Ingredients' in df.columns:
            recipe_info['ingredients'] = 'Ingredients'
            print(f"✅ Ingredients column: 'Ingredients'")
        
        if 'Instructions' in df.columns:
            recipe_info['instructions'] = 'Instructions'
            print(f"✅ Instructions column: 'Instructions'")
        
        # If any missing, try to find alternatives
        if recipe_info['title'] is None:
            for col in df.columns:
                if 'title' in col.lower() or 'name' in col.lower():
                    recipe_info['title'] = col
                    print(f"📝 Found title column: '{col}'")
                    break
        
        return recipe_info
    
    def link_images_to_recipes(self, df, image_files, image_col, recipe_cols):
        """Link images to recipes based on filenames"""
        print("\n🔗 Linking images to recipes...")
        
        linked_data = []
        linked_count = 0
        
        # Create a mapping of image filename to full path (case-insensitive)
        image_map = {}
        for img_path in image_files:
            filename = os.path.basename(img_path)
            image_map[filename.lower()] = img_path
        
        print(f"📁 Created mapping for {len(image_map)} images")
        
        # Process each recipe
        total_rows = min(len(df), 2000)  # Process first 2000 for speed
        for idx in range(total_rows):
            try:
                row = df.iloc[idx]
                
                # Get recipe data
                title = str(row[recipe_cols['title']]) if recipe_cols['title'] and pd.notna(row[recipe_cols['title']]) else f"Recipe_{idx}"
                ingredients = str(row[recipe_cols['ingredients']]) if recipe_cols['ingredients'] and pd.notna(row[recipe_cols['ingredients']]) else ""
                instructions = str(row[recipe_cols['instructions']]) if recipe_cols['instructions'] and pd.notna(row[recipe_cols['instructions']]) else ""
                
                # Clean data
                title = title.strip()
                ingredients = ingredients.strip()
                instructions = instructions.strip()
                
                # Find matching image
                image_path = None
                
                if image_col:
                    # Get image filename from CSV
                    image_filename = str(row[image_col]) if pd.notna(row[image_col]) else ""
                    image_filename = image_filename.strip()
                    
                    if image_filename:
                        # Try exact match (case-insensitive)
                        if image_filename.lower() in image_map:
                            image_path = image_map[image_filename.lower()]
                        else:
                            # Try to find similar filename
                            for img_key in image_map.keys():
                                if image_filename.lower() in img_key.lower() or img_key.lower() in image_filename.lower():
                                    image_path = image_map[img_key]
                                    break
                
                # If still no image, try matching by title
                if not image_path:
                    # Clean title for matching
                    clean_title = self.clean_text(title)
                    
                    for img_key, img_path in image_map.items():
                        clean_img = self.clean_text(os.path.splitext(img_key)[0])
                        
                        # Check for common words
                        title_words = set(clean_title.split()[:5])  # First 5 words
                        img_words = set(clean_img.split()[:5])
                        
                        common_words = title_words.intersection(img_words)
                        if len(common_words) >= 2:  # At least 2 common words
                            image_path = img_path
                            break
                
                if image_path:
                    linked_count += 1
                
                # Add to dataset
                linked_data.append({
                    'id': idx,
                    'title': title,
                    'ingredients': ingredients,
                    'instructions': instructions,
                    'image_filename': image_filename if 'image_filename' in locals() else "",
                    'image_path': image_path,
                    'has_image': image_path is not None,
                    'source': 'CSV + Image Folder'
                })
                
                if (idx + 1) % 100 == 0:
                    print(f"  Processed {idx + 1} recipes...")
                    
            except Exception as e:
                print(f"⚠️ Error processing row {idx}: {e}")
                continue
        
        print(f"\n📊 Linking Results:")
        print(f"  Total recipes processed: {len(linked_data)}")
        print(f"  Recipes with images: {linked_count}")
        print(f"  Recipes without images: {len(linked_data) - linked_count}")
        print(f"  Success rate: {linked_count/len(linked_data)*100:.1f}%")
        
        # Show sample matches
        print(f"\n🎯 Sample matches:")
        matches = [d for d in linked_data if d['has_image']]
        for i, match in enumerate(matches[:5]):
            print(f"  {i+1}. Recipe: {match['title'][:30]}...")
            print(f"     Image: {os.path.basename(match['image_path'])}")
        
        return linked_data
    
    def clean_text(self, text):
        """Clean text for matching"""
        text = str(text).lower()
        text = re.sub(r'[^\w\s]', ' ', text)  # Remove punctuation
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def save_linked_data(self, linked_data):
        """Save the linked dataset"""
        print("\n💾 Saving linked dataset...")
        
        # Save as JSON
        json_path = os.path.join(self.output_dir, "linked_recipes_images.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(linked_data, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Linked data saved to: {json_path}")
        
        # Copy images to organized folder
        self.organize_images(linked_data)
        
        # Create summary CSV
        self.create_summary(linked_data)
        
        return json_path
    
    def organize_images(self, linked_data):
        """Copy and organize linked images"""
        images_dir = os.path.join(self.output_dir, "organized_images")
        os.makedirs(images_dir, exist_ok=True)
        
        print(f"\n📸 Organizing images to: {images_dir}")
        
        copied_count = 0
        for item in linked_data:
            if item['has_image'] and item['image_path'] and os.path.exists(item['image_path']):
                try:
                    # Create safe filename
                    safe_title = "".join(c for c in item['title'] if c.isalnum() or c in (' ', '-', '_')).rstrip()
                    safe_title = safe_title[:50]  # Limit length
                    
                    # Get original extension
                    ext = os.path.splitext(item['image_path'])[1].lower()
                    if not ext:  # If no extension, use .jpg
                        ext = '.jpg'
                    
                    # New filename
                    new_filename = f"{item['id']}_{safe_title}{ext}"
                    new_path = os.path.join(images_dir, new_filename)
                    
                    # Copy image
                    shutil.copy2(item['image_path'], new_path)
                    
                    # Update item with new path
                    item['organized_image_path'] = new_path
                    
                    copied_count += 1
                    
                    if copied_count % 100 == 0:
                        print(f"  Copied {copied_count} images...")
                        
                except Exception as e:
                    print(f"⚠️ Error copying image for '{item['title']}': {e}")
        
        print(f"✅ Organized {copied_count} images")
        
        # Save updated data
        updated_path = os.path.join(self.output_dir, "linked_recipes_with_paths.json")
        with open(updated_path, 'w', encoding='utf-8') as f:
            json.dump(linked_data, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Updated data saved to: {updated_path}")
    
    def create_summary(self, linked_data):
        """Create a summary CSV"""
        import pandas as pd
        
        summary_data = []
        for item in linked_data:
            summary_data.append({
                'id': item['id'],
                'title': item['title'][:50],
                'has_image': item['has_image'],
                'image_filename': os.path.basename(item['image_path']) if item['image_path'] else '',
                'ingredients_length': len(str(item['ingredients'])),
                'instructions_length': len(str(item['instructions']))
            })
        
        df_summary = pd.DataFrame(summary_data)
        csv_path = os.path.join(self.output_dir, "dataset_summary.csv")
        df_summary.to_csv(csv_path, index=False, encoding='utf-8')
        
        print(f"📊 Summary saved to: {csv_path}")
    
    def run(self):
        """Main pipeline"""
        print("=" * 70)
        print("🔗 IMAGE-RECIPE LINKING PIPELINE")
        print("=" * 70)
        
        # Load data
        df, image_files = self.load_data()
        
        if df is None:
            print("❌ Cannot proceed without CSV")
            return
        
        # Find columns
        image_col = self.find_image_column(df)
        recipe_cols = self.find_recipe_columns(df)
        
        print(f"\n🎯 Using columns:")
        print(f"  Image column: {image_col}")
        print(f"  Title column: {recipe_cols['title']}")
        print(f"  Ingredients column: {recipe_cols['ingredients']}")
        print(f"  Instructions column: {recipe_cols['instructions']}")
        
        # Link images to recipes
        linked_data = self.link_images_to_recipes(df, image_files, image_col, recipe_cols)
        
        if not linked_data:
            print("❌ No data linked")
            return
        
        # Save results
        self.save_linked_data(linked_data)
        
        print("\n" + "=" * 70)
        print("✅ LINKING COMPLETE!")
        print("=" * 70)
        
        # Statistics
        total = len(linked_data)
        with_images = sum(1 for d in linked_data if d['has_image'])
        
        print(f"\n📊 Final Statistics:")
        print(f"  Total recipes: {total}")
        print(f"  Recipes with linked images: {with_images} ({with_images/total*100:.1f}%)")
        print(f"  Output folder: {self.output_dir}")
        
        # Show output files
        print(f"\n📁 Generated files:")
        for file in os.listdir(self.output_dir):
            file_path = os.path.join(self.output_dir, file)
            if os.path.isfile(file_path):
                size = os.path.getsize(file_path) / 1024  # KB
                print(f"  - {file} ({size:.1f} KB)")

if __name__ == "__main__":
    linker = ImageRecipeLinker()
    linker.run()