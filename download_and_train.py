import os
import kaggle
import zipfile
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
from PIL import Image
import json
from django.conf import settings

class RecipeDataset:
    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        self.images_dir = os.path.join(data_dir, 'images')
        self.recipes_file = os.path.join(data_dir, 'recipes.json')
        
    def download_dataset(self):
        """Download dataset from Kaggle"""
        # You need to set up Kaggle API first:
        # 1. Go to https://www.kaggle.com/account
        # 2. Create API token
        # 3. Place kaggle.json in ~/.kaggle/
        
        print("Downloading dataset...")
        
        # Example dataset - Food 101
        # kaggle.api.dataset_download_files('dansbecker/food-101', path=self.data_dir, unzip=True)
        
        # For recipe generation, we need image-recipe pairs
        # You can use: https://www.kaggle.com/datasets/pes12017000148/food-ingredients-and-recipe-dataset-with-images
        
        print("Please download the dataset manually from:")
        print("https://www.kaggle.com/datasets/pes12017000148/food-ingredients-and-recipe-dataset-with-images")
        print("Extract to the 'data' folder")
    
    def prepare_data(self, max_samples=10000):
        """Prepare training data"""
        print("Preparing data...")
        
        # Load recipes
        with open(self.recipes_file, 'r') as f:
            recipes = json.load(f)
        
        # Prepare image paths and recipes
        image_paths = []
        recipe_texts = []
        
        for i, recipe in enumerate(recipes[:max_samples]):
            # Construct image path
            img_name = recipe.get('image_name', f"{i}.jpg")
            img_path = os.path.join(self.images_dir, img_name)
            
            if os.path.exists(img_path):
                # Create recipe text
                title = recipe.get('title', '')
                ingredients = ' '.join(recipe.get('ingredients', []))
                instructions = ' '.join(recipe.get('instructions', []))
                
                full_text = f"{title} {ingredients} {instructions}"
                image_paths.append(img_path)
                recipe_texts.append(full_text)
        
        return image_paths, recipe_texts
    
    def create_tokenizer(self, texts, vocab_size=10000):
        """Create tokenizer for recipe texts"""
        tokenizer = Tokenizer(num_words=vocab_size, oov_token='<OOV>')
        tokenizer.fit_on_texts(texts)
        
        # Save tokenizer
        tokenizer_path = os.path.join(self.data_dir, 'tokenizer.pkl')
        with open(tokenizer_path, 'wb') as f:
            pickle.dump(tokenizer, f)
        
        return tokenizer
    
    def text_to_sequences(self, texts, tokenizer, max_length=100):
        """Convert texts to sequences"""
        sequences = tokenizer.texts_to_sequences(texts)
        padded = pad_sequences(sequences, maxlen=max_length, padding='post')
        return padded

def train_model():
    """Train the recipe generation model"""
    print("Starting model training...")
    
    # Initialize dataset
    dataset = RecipeDataset('data')
    
    # Download dataset (uncomment when ready)
    # dataset.download_dataset()
    
    # Prepare data
    image_paths, recipe_texts = dataset.prepare_data(max_samples=5000)
    
    if len(image_paths) == 0:
        print("No data found. Please download the dataset first.")
        return
    
    # Create tokenizer
    tokenizer = dataset.create_tokenizer(recipe_texts)
    
    # Convert texts to sequences
    sequences = dataset.text_to_sequences(recipe_texts, tokenizer)
    
    # Split data
    X_train_paths, X_val_paths, y_train, y_val = train_test_split(
        image_paths, sequences, test_size=0.2, random_state=42
    )
    
    # Create data generator
    def data_generator(image_paths, sequences, batch_size=32):
        while True:
            for i in range(0, len(image_paths), batch_size):
                batch_paths = image_paths[i:i+batch_size]
                batch_sequences = sequences[i:i+batch_size]
                
                batch_images = []
                for path in batch_paths:
                    try:
                        img = Image.open(path)
                        img = img.resize((224, 224))
                        img_array = np.array(img)
                        
                        if len(img_array.shape) == 2:
                            img_array = np.stack([img_array]*3, axis=-1)
                        elif img_array.shape[2] == 4:
                            img_array = img_array[:, :, :3]
                        
                        img_array = img_array.astype('float32') / 255.0
                        batch_images.append(img_array)
                    except:
                        # Use placeholder if image fails to load
                        placeholder = np.ones((224, 224, 3)) * 0.5
                        batch_images.append(placeholder)
                
                # Prepare inputs and targets
                X_images = np.array(batch_images)
                X_text = batch_sequences[:, :-1]  # Input text
                y = batch_sequences[:, 1:]        # Target text
                
                yield [X_images, X_text], y
    
    # Initialize model
    from recipe_generator.recipe_generator import RecipeGenerator
    generator = RecipeGenerator()
    model = generator.build_model()
    
    # Create generators
    train_gen = data_generator(X_train_paths, y_train, batch_size=16)
    val_gen = data_generator(X_val_paths, y_val, batch_size=16)
    
    # Calculate steps per epoch
    steps_per_epoch = len(X_train_paths) // 16
    val_steps = len(X_val_paths) // 16
    
    # Callbacks
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            'models/recipe_model_best.h5',
            save_best_only=True,
            monitor='val_loss'
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3
        )
    ]
    
    # Train model
    print("Training model...")
    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_gen,
        validation_steps=val_steps,
        epochs=20,
        callbacks=callbacks
    )
    
    # Save final model
    model.save('media/models/recipe_model.h5')
    
    # Save training history
    history_df = pd.DataFrame(history.history)
    history_df.to_csv('models/training_history.csv', index=False)
    
    print("Training completed!")

if __name__ == "__main__":
    train_model()