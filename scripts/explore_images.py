import os
from pathlib import Path

def explore_images_folder():
    images_path = r"D:\ML Projects\Recipe_Generation\data\Food Images\Food Images"
    
    print(f"🔍 Exploring images folder: {images_path}")
    
    if not os.path.exists(images_path):
        print("❌ Images folder does not exist!")
        return []
    
    # Get all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.webp'}
    image_files = []
    
    for root, dirs, files in os.walk(images_path):
        for file in files:
            if any(file.lower().endswith(ext) for ext in image_extensions):
                full_path = os.path.join(root, file)
                image_files.append(full_path)
    
    print(f"📸 Found {len(image_files)} image files")
    
    # Show some sample files
    if image_files:
        print(f"\n📋 Sample image files:")
        for img in image_files[:10]:
            print(f"  - {os.path.basename(img)}")
        
        # Get folder structure
        print(f"\n📁 Folder structure:")
        for root, dirs, files in os.walk(images_path, topdown=True):
            level = root.replace(images_path, '').count(os.sep)
            indent = ' ' * 2 * level
            print(f'{indent}{os.path.basename(root)}/')
            subindent = ' ' * 2 * (level + 1)
            for file in files[:3]:  # Show first 3 files per folder
                if any(file.lower().endswith(ext) for ext in image_extensions):
                    print(f'{subindent}{file}')
            if len(files) > 3:
                print(f'{subindent}... and {len(files)-3} more')
    
    return image_files

if __name__ == "__main__":
    images = explore_images_folder()
    
    if images:
        # Check if images match recipe names
        print("\n🔗 Checking if images can be matched with recipes...")
        
        # Load recipes
        recipes_path = "data/processed/recipes.json"
        if os.path.exists(recipes_path):
            import json
            with open(recipes_path, 'r', encoding='utf-8') as f:
                recipes = json.load(f)
            
            print(f"📝 You have {len(recipes)} recipes")
            
            # Extract food names from image filenames
            image_foods = set()
            for img_path in images[:20]:  # Check first 20
                filename = os.path.basename(img_path).lower()
                # Remove extension
                name = os.path.splitext(filename)[0]
                # Clean up name
                name = name.replace('_', ' ').replace('-', ' ').strip()
                image_foods.add(name)
            
            print(f"\n🍽️ Food names from images (sample):")
            for food in list(image_foods)[:10]:
                print(f"  - {food}")