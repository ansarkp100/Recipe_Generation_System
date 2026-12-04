# scripts/train_with_real_images.py
"""
Train a compact image->recipe generator on your linked dataset.

Key changes from larger version:
- Reduced vocab_size / max_sequence_length / batch_size for CPU friendliness
- Text cleaning + <start> token
- Sampling-based generation (temperature) to avoid repeated tokens
- Saves tokenizer & model to media/models/
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.applications import EfficientNetB0
from PIL import Image
import pickle
from sklearn.model_selection import train_test_split
import random
import re

# Reduce TF logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


class RealImageRecipeModel:
    def __init__(self):
        self.tokenizer = None
        self.max_sequence_length = 60    # reduced from 100
        self.vocab_size = 10000          # reduced vocab for easier learning
        self.image_size = (224, 224)
        self.batch_size = 8              # small batch to avoid OOM; lower if still OOM
        self.max_samples_default = 800   # limit training samples initially
        self.models_dir = os.path.join('media', 'models')
        os.makedirs(self.models_dir, exist_ok=True)

    # ---------------- Dataset loading & preprocessing ----------------
    def load_dataset(self):
        """Load the image-recipe dataset the pipeline produces."""
        dataset_path = os.path.join("data", "dataset_final", "image_recipe_pairs_with_paths.json")
        if not os.path.exists(dataset_path):
            print("❌ Dataset not found. Run scripts/create_image_recipe_dataset.py first!")
            return []

        with open(dataset_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)

        # Keep only items with organized_image_path present
        dataset_with_images = [item for item in dataset if item.get('organized_image_path') and os.path.exists(item.get('organized_image_path'))]

        print(f"📊 Loaded {len(dataset_with_images)} image-recipe pairs from {dataset_path}")

        if dataset_with_images:
            print("📝 Sample:")
            print(f"  Title: {dataset_with_images[0].get('title')}")
            print(f"  Image: {os.path.basename(dataset_with_images[0].get('organized_image_path'))}")

        return dataset_with_images

    def preprocess_image(self, image_path):
        try:
            img = Image.open(image_path).convert('RGB').resize(self.image_size)
            arr = np.array(img).astype('float32') / 255.0
            return arr
        except Exception as e:
            print(f"⚠️ Error loading image {image_path}: {e}")
            return None

    def clean_text(self, s):
        s = str(s).lower()
        # Remove digits (numbers often cause token 1 to be '1')
        s = re.sub(r'\d+', ' ', s)
        # Remove punctuation but keep basic separators
        s = re.sub(r'[^\w\s]', ' ', s)
        s = re.sub(r'\s+', ' ', s).strip()
        return s

    def prepare_text_data(self, dataset):
        """Combine title/ingredients/instructions into a single text blob per recipe and clean."""
        print("\n📝 Preparing text data...")
        texts = []
        for item in dataset:
            title = item.get('title', '') or ''
            ingredients = item.get('ingredients', '') or ''
            instructions = item.get('instructions', '') or ''
            # If instructions is a list, join
            if isinstance(instructions, list):
                instructions = ' '.join(instructions)
            blob = f"{title} {ingredients} {instructions}"
            blob = self.clean_text(blob)
            # prepend <start> token to mark beginning for generation
            blob = "<start> " + blob
            texts.append(blob)
        print(f"📊 Prepared {len(texts)} text samples")
        return texts

    def create_tokenizer(self, texts):
        """Create tokenizer with limited vocabulary and save it."""
        print("\n🔤 Creating tokenizer...")
        # limit vocab size (num_words) and include OOV token
        self.tokenizer = Tokenizer(
            num_words=self.vocab_size,
            oov_token='<OOV>',
            filters=''  # we already cleaned text
        )
        self.tokenizer.fit_on_texts(texts)

        # Save tokenizer
        tokenizer_path = os.path.join(self.models_dir, 'real_tokenizer.pkl')
        with open(tokenizer_path, 'wb') as f:
            pickle.dump(self.tokenizer, f)
        print(f"✅ Tokenizer saved: {tokenizer_path}")
        # Debug: show what index 1 corresponds to
        print("🔎 Debug top tokens (first 20):")
        for i, (w, c) in enumerate(sorted(self.tokenizer.word_counts.items(), key=lambda x: x[1], reverse=True)[:20]):
            print(f"  {i+1}. '{w}': {c}")
        print("Index 1 maps to:", self.tokenizer.index_word.get(1))
        return self.tokenizer

    # ---------------- Model builders ----------------
    def build_image_encoder(self):
        """Build image encoder using EfficientNet with a compact top."""
        print("\n🏗️ Building image encoder (compact top)...")
        base_model = EfficientNetB0(include_top=False, weights='imagenet', input_shape=(*self.image_size, 3))
        base_model.trainable = False

        inputs = keras.Input(shape=(*self.image_size, 3))
        x = base_model(inputs, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(256, activation='relu')(x)   # reduced
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(128, activation='relu')(x)   # reduced
        outputs = layers.Dense(128, activation='relu')(x)
        return keras.Model(inputs, outputs, name='image_encoder')

    def build_text_decoder(self):
        """Build compact text decoder (smaller LSTMs)."""
        print("\n🏗️ Building text decoder (compact LSTMs)...")
        image_input = layers.Input(shape=(128,), name='image_features')
        image_dense = layers.Dense(128, activation='relu')(image_input)
        image_repeat = layers.RepeatVector(self.max_sequence_length)(image_dense)

        text_input = layers.Input(shape=(self.max_sequence_length,), name='text_input')
        text_embedding = layers.Embedding(input_dim=self.vocab_size, output_dim=256, mask_zero=True)(text_input)

        combined = layers.Concatenate()([image_repeat, text_embedding])

        lstm1 = layers.LSTM(256, return_sequences=True, dropout=0.3)(combined)
        lstm2 = layers.LSTM(128, return_sequences=True, dropout=0.3)(lstm1)

        outputs = layers.TimeDistributed(layers.Dense(self.vocab_size, activation='softmax'))(lstm2)

        return keras.Model(inputs=[image_input, text_input], outputs=outputs, name='text_decoder')

    def build_model(self):
        """Build combined model (image -> text)."""
        print("\n🏗️ Building complete model...")
        image_encoder = self.build_image_encoder()
        text_decoder = self.build_text_decoder()

        image_input = keras.Input(shape=(*self.image_size, 3), name='image_input')
        text_input = keras.Input(shape=(self.max_sequence_length,), name='text_input')

        image_features = image_encoder(image_input)
        recipe_output = text_decoder([image_features, text_input])

        model = keras.Model(inputs=[image_input, text_input], outputs=recipe_output, name='real_recipe_generator')

        model.compile(optimizer=keras.optimizers.Adam(learning_rate=5e-4),
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
        model.summary()
        return model

    # ---------------- Training data preparation ----------------
    def prepare_training_data(self, dataset, tokenizer, max_samples=None):
        """Prepare training arrays (images, text_in, text_out)"""
        print("\n🎯 Preparing training data...")

        if max_samples is None:
            max_samples = self.max_samples_default

        if len(dataset) > max_samples:
            dataset = dataset[:max_samples]
            print(f"ℹ️ Limiting to first {max_samples} samples for this run")

        images = []
        texts = []

        for i, item in enumerate(dataset):
            img = self.preprocess_image(item.get('organized_image_path'))
            if img is None:
                continue

            # Prepare recipe text (already cleaned in prepare_text_data)
            text_blob = f"{item.get('title','')} {item.get('ingredients','')} {item.get('instructions','')}"
            # If instructions is list
            if isinstance(item.get('instructions'), list):
                text_blob = f"{item.get('title','')} {item.get('ingredients','')} {' '.join(item.get('instructions'))}"
            text_blob = self.clean_text(text_blob)
            text_blob = "<start> " + text_blob

            images.append(img)
            texts.append(text_blob)

            if (i + 1) % 200 == 0:
                print(f"  Processed {i+1} samples...")

        print(f"✅ Processed {len(images)} image-text pairs")

        # Sequences
        sequences = tokenizer.texts_to_sequences(texts)
        text_sequences = pad_sequences(sequences, maxlen=self.max_sequence_length, padding='post', truncating='post')

        # Create targets (shifted by 1)
        text_targets = np.zeros_like(text_sequences)
        text_targets[:, :-1] = text_sequences[:, 1:]
        text_targets[:, -1] = 0  # last target is padding / 0

        images_array = np.array(images, dtype='float32')
        text_sequences_array = np.array(text_sequences, dtype='int32')
        text_targets_array = np.array(text_targets, dtype='int32')

        print("Shapes -> images:", images_array.shape, "X_text:", text_sequences_array.shape, "y_text:", text_targets_array.shape)
        return images_array, text_sequences_array, text_targets_array

    # ---------------- Training ----------------
    def train(self, model, X_images, X_text, y_text, epochs=15, batch_size=None):
        print("\n🚀 Training with REAL images and recipes...")
        if batch_size is None:
            batch_size = self.batch_size

        # Simple split
        split_idx = int(len(X_images) * 0.8)
        X_train_img = X_images[:split_idx]
        X_val_img = X_images[split_idx:]
        X_train_text = X_text[:split_idx]
        X_val_text = X_text[split_idx:]
        y_train = y_text[:split_idx]
        y_val = y_text[split_idx:]

        print(f"📊 Training set: {len(X_train_img)} samples")
        print(f"📊 Validation set: {len(X_val_img)} samples")
        print(f"🏷️ Batch size: {batch_size}")

        callbacks = [
            keras.callbacks.ModelCheckpoint(
                os.path.join(self.models_dir, 'real_recipe_model_best.h5'),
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
                patience=3,
                min_lr=1e-6
            )
        ]

        history = model.fit(
            [X_train_img, X_train_text], y_train,
            validation_data=([X_val_img, X_val_text], y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )

        # Save final model
        model.save(os.path.join(self.models_dir, 'real_recipe_model.h5'))
        print(f"\n✅ Model saved to {self.models_dir}")
        return history

    # ---------------- Sampling helper for generation ----------------
    def sample_with_temperature(self, preds, temperature=1.0):
        """Sample an index from a probability array using temperature."""
        preds = np.asarray(preds).astype('float64')
        if temperature <= 0:
            return int(np.argmax(preds))
        preds = np.log(preds + 1e-8) / temperature
        exp_preds = np.exp(preds)
        probs = exp_preds / np.sum(exp_preds)
        # handle numerical issues
        if np.any(np.isnan(probs)):
            return int(np.argmax(preds))
        return int(np.random.choice(len(probs), p=probs))

    def test_generation(self, model, tokenizer, temperature=0.8, num_images=3):
        """Test recipe generation with actual images from organized folder."""
        print("\n🧪 Testing recipe generation with YOUR images...")
        test_images_dir = os.path.join("data", "dataset_final", "organized_images")
        if not os.path.exists(test_images_dir):
            print("❌ Test images dir not found:", test_images_dir)
            return

        test_images = [os.path.join(test_images_dir, f) for f in os.listdir(test_images_dir)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if not test_images:
            print("❌ No test images found")
            return

        for img_path in test_images[:num_images]:
            print(f"\n📸 Testing with image: {os.path.basename(img_path)}")
            img = self.preprocess_image(img_path)
            if img is None:
                continue
            img_batch = np.expand_dims(img, axis=0)

            # Prepare seed sequence with <start>
            start_idx = tokenizer.word_index.get('<start>', tokenizer.word_index.get('<OOV>', 1))
            seq = np.zeros((1, self.max_sequence_length), dtype='int32')
            seq[0, 0] = start_idx

            generated_words = []
            for i in range(self.max_sequence_length - 1):
                preds = model.predict([img_batch, seq], verbose=0)  # (1, seq_len, vocab)
                # take predictions for current position i
                pred_probs = preds[0, i]
                pred_id = self.sample_with_temperature(pred_probs, temperature=temperature)
                if pred_id == 0:
                    break
                word = tokenizer.index_word.get(pred_id, '')
                if word:
                    generated_words.append(word)
                # update seq
                if i + 1 < self.max_sequence_length:
                    seq[0, i + 1] = pred_id

            print("📝 Generated:", ' '.join(generated_words[:50]), "...")
            # Short summary formatting
            title = ' '.join(generated_words[:6]) or "Generated Recipe"
            print(f"Title (preview): {title}")

# ----------------- main -----------------
def main():
    print("=" * 70)
    print("🍳 REAL IMAGE-TO-RECIPE MODEL TRAINING (compact settings)")
    print("=" * 70)

    trainer = RealImageRecipeModel()

    # 1) Load dataset
    dataset = trainer.load_dataset()
    if not dataset:
        print("\n❌ No dataset found. Please run:")
        print("   python scripts/create_image_recipe_dataset.py")
        return

    # 2) Prepare texts and tokenizer
    texts = trainer.prepare_text_data(dataset)
    tokenizer = trainer.create_tokenizer(texts)

    # 3) Prepare training arrays (limit samples to avoid OOM)
    X_images, X_text, y_text = trainer.prepare_training_data(
        dataset,
        tokenizer,
        max_samples=trainer.max_samples_default
    )

    # 4) Build model
    model = trainer.build_model()

    # 5) Train
    print("\n" + "=" * 70)
    print("🚀 STARTING TRAINING")
    print("=" * 70)

    history = trainer.train(
        model,
        X_images,
        X_text,
        y_text,
        epochs=15,
        batch_size=trainer.batch_size
    )

    # 6) Test generation
    trainer.test_generation(model, tokenizer)

    print("\n" + "=" * 70)
    print("✅ TRAINING COMPLETE!")
    print("=" * 70)
    print("\n🎯 Model learned from:")
    print(f"  📸 {len(X_images)} REAL food images from YOUR collection")
    print(f"  📝 {len(dataset)} REAL recipes from YOUR dataset")
    print(f"  🔤 Vocabulary of {len(tokenizer.word_index)} tokens (limited to {trainer.vocab_size})")
    print("\n📁 Output files (in media/models/):")
    print("  real_recipe_model.h5")
    print("  real_recipe_model_best.h5")
    print("  real_tokenizer.pkl")


if __name__ == "__main__":
    main()
