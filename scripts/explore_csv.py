import pandas as pd
import os

def explore_csv_file():
    csv_path = r"D:\ML Projects\Recipe_Generation\data\Food Ingredients and Recipe Dataset with Image Name Mapping.csv"
    
    print(f"📁 Exploring CSV file: {csv_path}")
    
    if not os.path.exists(csv_path):
        print("❌ CSV file not found!")
        return None
    
    try:
        # Try different encodings
        encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']
        
        for encoding in encodings:
            try:
                df = pd.read_csv(csv_path, encoding=encoding, nrows=5)
                print(f"✅ Successfully read with {encoding} encoding")
                break
            except UnicodeDecodeError:
                continue
        
        # If still not loaded, try without encoding
        if 'df' not in locals():
            df = pd.read_csv(csv_path, nrows=5)
        
        print(f"\n📊 File shape: {df.shape}")
        print(f"📋 Columns ({len(df.columns)}):")
        for i, col in enumerate(df.columns):
            print(f"  {i+1}. {col}")
        
        print(f"\n📝 First 3 rows:")
        print(df.head(3).to_string())
        
        # Check for image-related columns
        image_cols = [col for col in df.columns if 'image' in str(col).lower()]
        print(f"\n📷 Image-related columns: {image_cols}")
        
        # Check for recipe text columns
        recipe_cols = []
        for col in df.columns:
            col_lower = str(col).lower()
            if any(word in col_lower for word in ['title', 'name', 'ingredient', 'instruction', 'direction', 'step', 'method']):
                recipe_cols.append(col)
        
        print(f"📝 Recipe-related columns: {recipe_cols}")
        
        # Show sample data from important columns
        if recipe_cols:
            print(f"\n🎯 Sample data from recipe columns:")
            for col in recipe_cols[:3]:  # Show first 3 recipe columns
                sample = df[col].iloc[0] if not df[col].isna().all() else "Empty"
                print(f"  {col}: {str(sample)[:100]}...")
        
        return df
        
    except Exception as e:
        print(f"❌ Error reading CSV: {e}")
        return None

if __name__ == "__main__":
    df = explore_csv_file()
    
    if df is not None:
        # Check if there's an image filename column
        print("\n🔍 Looking for image filename patterns...")
        
        # Get all column names that might contain image filenames
        possible_image_cols = []
        for col in df.columns:
            # Check column values for image file patterns
            sample_values = df[col].dropna().head(5).astype(str).tolist()
            for val in sample_values:
                if any(val.lower().endswith(ext) for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']):
                    possible_image_cols.append(col)
                    break
        
        if possible_image_cols:
            print(f"✅ Found potential image filename columns: {possible_image_cols}")
            for col in possible_image_cols:
                print(f"\n  Column '{col}' sample filenames:")
                filenames = df[col].dropna().head(5).tolist()
                for f in filenames:
                    print(f"    - {f}")
        else:
            print("❌ No obvious image filename columns found")