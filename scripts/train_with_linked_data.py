import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
from sklearn.model_selection import train_test_split
import gc


class MemoryEfficientTrainer:
    def __init__(self):
        self.dataset_path = "data/linked_dataset/linked_recipes_with_paths.json"
        self.tokenizer = None
        self.max_seq_len = 50  # Reduced for speed
        self.vocab_size = 3000  # Reduced vocabulary (max tokens kept)
        self.image_size = (128, 128)  # Smaller images for speed
        self.batch_size = 4  # Smaller batch size

    def load_linked_data(self):
        """Load dataset paths only, not images"""
        print("📥 Loading linked dataset paths...")

        if not os.path.exists(self.dataset_path):
            print(f"❌ Linked dataset not found: {self.dataset_path}")
            print("   Run: python scripts/link_images_recipes.py first")
            return []

        with open(self.dataset_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Filter only items with images
        data_with_images = [d for d in data if d.get('has_image') and d.get('organized_image_path')]

        print(f"✅ Loaded {len(data_with_images)} linked image-recipe pairs")

        # Use only 500 samples for speed during experimentation
        data_with_images = data_with_images[:500]
        print(f"📊 Using first {len(data_with_images)} samples for training")

        return data_with_images

    def create_tf_dataset(self, data, tokenizer, shuffle=True):
        """
        Precompute sequences & targets (numpy arrays) and return a tf.data.Dataset that
        reads images and yields ((image, seq), target).
        Works well for small-to-medium datasets (your 500-sample setting).
        """
        print("🧩 Precomputing sequences & targets...")

        image_paths = []
        sequences = []
        targets = []

        for item in data:
            # image path (string)
            image_paths.append(item['organized_image_path'])

            # text combined (safely access fields)
            title = item.get('title', '')
            ingredients = item.get('ingredients', '')
            instructions = item.get('instructions', '')
            text = f"{title} {ingredients}"
            if instructions:
                text += f" {instructions}"

            # convert to sequence and pad
            seq = tokenizer.texts_to_sequences([text])[0]
            padded = pad_sequences([seq], maxlen=self.max_seq_len, padding='post')[0].astype('int32')

            # target: next-token prediction (shifted left)
            target = np.zeros(self.max_seq_len, dtype='int32')
            target[:-1] = padded[1:]

            sequences.append(padded)
            targets.append(target)

        image_paths = np.array(image_paths, dtype=object)   # dtype=object for strings
        sequences = np.stack(sequences, axis=0)             # (N, seq_len)
        targets = np.stack(targets, axis=0)                 # (N, seq_len)

        print(f"  Built arrays: images={image_paths.shape[0]}, seqs={sequences.shape}, targets={targets.shape}")

        # Create dataset from tensors that TF understands
        ds = tf.data.Dataset.from_tensor_slices((image_paths, sequences, targets))

        def _load_image(path, seq, tgt):
            # read and decode image
            img = tf.io.read_file(path)
            # If your images are JPEGs you can use decode_jpeg for better performance:
            try:
                img = tf.image.decode_jpeg(img, channels=3)
            except tf.errors.InvalidArgumentError:
                # fallback to decode_image for mixed formats
                img = tf.image.decode_image(img, channels=3)

            img = tf.image.convert_image_dtype(img, tf.float32)  # [0,1]
            img = tf.image.resize(img, self.image_size)

            # set shapes so TF knows static dimensions (avoids unknown-shape errors)
            img.set_shape([self.image_size[0], self.image_size[1], 3])
            seq.set_shape([self.max_seq_len])
            tgt.set_shape([self.max_seq_len])

            return (img, seq), tgt

        ds = ds.map(_load_image, num_parallel_calls=tf.data.AUTOTUNE)

        if shuffle:
            ds = ds.shuffle(buffer_size=max(1000, image_paths.shape[0]))

        ds = ds.batch(self.batch_size, drop_remainder=False)
        ds = ds.prefetch(tf.data.AUTOTUNE)
        return ds

    def create_tokenizer(self, data):
        """Create tokenizer from recipe texts"""
        print("\n🔤 Creating tokenizer...")

        # Extract texts only
        texts = []
        for i, item in enumerate(data):
            title = item.get('title', '')
            ingredients = item.get('ingredients', '')
            instructions = item.get('instructions', '')
            recipe_text = f"{title} {ingredients}"
            if instructions:
                recipe_text += f" {instructions}"
            texts.append(recipe_text)

            if i % 100 == 0:
                print(f"  Processed {i} texts for tokenizer...")

        # Use num_words to limit the tokenizer but keep +1 for padding
        self.tokenizer = Tokenizer(
            num_words=self.vocab_size,
            oov_token='<OOV>',
            filters='!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n'
        )
        self.tokenizer.fit_on_texts(texts)

        # Save tokenizer object
        os.makedirs('media/models', exist_ok=True)
        with open('media/models/tf_tokenizer.pkl', 'wb') as f:
            pickle.dump(self.tokenizer, f)

        print(f"📊 Tokenizer created. word_index size: {len(self.tokenizer.word_index)} (num_words={self.vocab_size})")

        return self.tokenizer

    def build_simple_model(self):
        """Build a simpler model for faster training"""
        print("\n🏗️ Building simple model...")

        # Determine actual vocabulary size to use in Embedding and final Dense
        if self.tokenizer is None:
            raise ValueError("Tokenizer must be created before building model")

        # +1 to account for padding index (0) and ensure we don't use indices > num_words
        actual_vocab = min(self.vocab_size, len(self.tokenizer.word_index) + 1)

        # Image encoder - simpler CNN
        image_input = layers.Input(shape=(*self.image_size, 3), name='image_input')

        x = layers.Conv2D(32, (3, 3), activation='relu')(image_input)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Conv2D(64, (3, 3), activation='relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Flatten()(x)
        image_features = layers.Dense(64, activation='relu')(x)

        # Text input
        text_input = layers.Input(shape=(self.max_seq_len,), dtype='int32', name='text_input')
        text_embed = layers.Embedding(input_dim=actual_vocab, output_dim=64, mask_zero=True)(text_input)

        # Combine
        image_repeated = layers.RepeatVector(self.max_seq_len)(image_features)
        combined = layers.Concatenate()([image_repeated, text_embed])

        # Simple LSTM
        lstm = layers.LSTM(128, return_sequences=True)(combined)

        # Output (predict next-token at each timestep)
        output = layers.TimeDistributed(layers.Dense(actual_vocab, activation='softmax'))(lstm)

        model = keras.Model(inputs=[image_input, text_input], outputs=output, name='simple_recipe_generator')

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss='sparse_categorical_crossentropy',
            metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name='sparse_categorical_accuracy')]
        )

        model.summary()
        return model

    def run(self):
        """Main training pipeline"""
        print("=" * 70)
        print("⚡ FAST IMAGE-RECIPE TRAINING")
        print("=" * 70)

        # Clear memory
        keras.backend.clear_session()
        gc.collect()

        # Load data
        data = self.load_linked_data()

        if not data:
            return

        # Create tokenizer
        tokenizer = self.create_tokenizer(data)
        self.tokenizer = tokenizer

        # Split data
        train_data, val_data = train_test_split(data, test_size=0.2, random_state=42)

        print(f"\n📊 Training samples: {len(train_data)}")
        print(f"📊 Validation samples: {len(val_data)}")

        # Create datasets
        train_dataset = self.create_tf_dataset(train_data, tokenizer, shuffle=True)
        val_dataset = self.create_tf_dataset(val_data, tokenizer, shuffle=False)

        # Build model
        model = self.build_simple_model()

        # Callbacks
        callbacks = [
            keras.callbacks.ModelCheckpoint('media/models/final_model.h5', save_best_only=True, monitor='val_loss'),
            keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
        ]

        # Train
        print("\n" + "=" * 70)
        print("🚀 STARTING TRAINING")
        print("=" * 70)

        history = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=5,
            callbacks=callbacks,
            verbose=1
        )

        print("\n" + "=" * 70)
        print("✅ TRAINING COMPLETE!")
        print("=" * 70)

        if history.history:
            if 'sparse_categorical_accuracy' in history.history:
                print(f"\n📊 Final training sparse token accuracy: {history.history['sparse_categorical_accuracy'][-1]:.4f}")
            if 'val_sparse_categorical_accuracy' in history.history:
                print(f"📊 Final validation sparse token accuracy: {history.history['val_sparse_categorical_accuracy'][-1]:.4f}")

        print("\n📁 Model saved to: media/models/final_model.h5")
        print("📁 Tokenizer saved to: media/models/tf_tokenizer.pkl")


if __name__ == "__main__":
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

    trainer = MemoryEfficientTrainer()
    trainer.run()
