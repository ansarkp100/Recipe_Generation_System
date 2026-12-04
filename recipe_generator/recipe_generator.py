# recipe_project/recipe_generator/recipe_generator.py
import os
import pickle
import numpy as np
from PIL import Image
import re
from django.conf import settings

import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.models import Model, load_model

# ---- CONFIG ----
# Use 224 if your training script uses 224x224 (scripts/train_with_real_images.py uses 224)
IMAGE_SIZE = (224, 224)
ENCODER_WEIGHTS = 'imagenet'

# file names used in repo (be consistent)
DEFAULT_MODEL_FILENAME = 'real_recipe_model.h5'      # pick canonical name used by your training script
DEFAULT_TOKENIZER_FILENAME = 'real_tokenizer.pkl'
DEFAULT_EMBEDDING_FILENAME = 'image_embeddings.npy'
DEFAULT_META_FILENAME = 'image_index_meta.pkl'

def make_encoder():
    """
    Build image encoder to match build_image_index.py and training encoder.
    EfficientNetB0 with global pooling produces the image vector used for retrieval.
    """
    base = EfficientNetB0(include_top=False, input_shape=(*IMAGE_SIZE, 3), weights=ENCODER_WEIGHTS)
    x = GlobalAveragePooling2D()(base.output)
    model = Model(inputs=base.input, outputs=x)
    return model

class RecipeGenerator:
    def __init__(self):
        self.seq_model = None          # optional seq2seq model for generative recipes
        self.tokenizer = None
        self.encoder = make_encoder()

        # model & index paths (use MEDIA_ROOT)
        models_dir = os.path.join(settings.MEDIA_ROOT, 'models')
        os.makedirs(models_dir, exist_ok=True)

        self.model_path = os.path.join(models_dir, DEFAULT_MODEL_FILENAME)
        self.tokenizer_path = os.path.join(models_dir, DEFAULT_TOKENIZER_FILENAME)
        self.emb_path = os.path.join(models_dir, DEFAULT_EMBEDDING_FILENAME)
        self.meta_path = os.path.join(models_dir, DEFAULT_META_FILENAME)

        # fallback: some earlier files in your repo use slightly different names; check them
        # allow fallback names (typo in your repo 'image_embedding.ny' -> support it)
        alt_emb = os.path.join(models_dir, 'image_embedding.ny')
        if not os.path.exists(self.emb_path) and os.path.exists(alt_emb):
            self.emb_path = alt_emb

        # storage
        self.embeddings = None
        self.meta = None

        # Try load tokenizer / seq model if present (not required for retrieval)
        self._load_index()
        self._load_tokenizer_and_model()

    # ----------------- Index / Tokenizer / Model loaders -----------------
    def _load_index(self):
        try:
            if os.path.exists(self.emb_path) and os.path.exists(self.meta_path):
                # load embeddings (can be .npy or other)
                try:
                    self.embeddings = np.load(self.emb_path)
                except Exception as e:
                    print("⚠️ Could not load embeddings with np.load:", e)
                    self.embeddings = None

                # Load meta (list/dict corresponding to embeddings)
                try:
                    with open(self.meta_path, 'rb') as f:
                        self.meta = pickle.load(f)
                except Exception as e:
                    print("⚠️ Could not load meta file:", e)
                    self.meta = None

                if self.embeddings is not None:
                    # ensure embeddings shape is (N, D)
                    if self.embeddings.ndim == 1:
                        self.embeddings = np.expand_dims(self.embeddings, axis=0)

                    # normalize (safety)
                    norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
                    norms[norms == 0] = 1.0
                    self.embeddings = self.embeddings / norms

                    print(f"✅ Image index loaded: {self.embeddings.shape[0]} items, dim={self.embeddings.shape[1]}")
                else:
                    print("⚠️ Embeddings file exists but failed to load.")
            else:
                print("⚠️ Image index files not found in media/models. Run scripts/build_image_index.py or ensure files exist.")
        except Exception as e:
            print("⚠️ Error loading image index:", e)
            self.embeddings = None
            self.meta = None

    def _load_tokenizer_and_model(self):
        """Try to load tokenizer and seq model if present (non-fatal)"""
        # Tokenizer
        try:
            if os.path.exists(self.tokenizer_path):
                with open(self.tokenizer_path, 'rb') as f:
                    self.tokenizer = pickle.load(f)
                print("✅ Tokenizer loaded:", self.tokenizer_path)
            else:
                print("ℹ️ Tokenizer not found at", self.tokenizer_path)
        except Exception as e:
            print("⚠️ Error loading tokenizer:", e)
            self.tokenizer = None

        # Sequence model (optional generative model)
        try:
            if os.path.exists(self.model_path):
                # Keras load_model; if custom objects required, add them here
                self.seq_model = load_model(self.model_path, compile=False)
                print("✅ Sequence model loaded:", self.model_path)
            else:
                print("ℹ️ Sequence model not found at", self.model_path)
        except Exception as e:
            print("⚠️ Error loading seq model:", e)
            self.seq_model = None

    def load_model(self, model_file=None, tokenizer_file=None):
        """
        Public method used by API if you want to explicitly load a model/tokenizer.
        """
        if model_file:
            self.model_path = model_file
        if tokenizer_file:
            self.tokenizer_path = tokenizer_file

        self._load_tokenizer_and_model()
        return (self.seq_model is not None or self.tokenizer is not None)

    def build_model(self):
        """
        Placeholder if API expects a build_model() method.
        Real training builds and saves models; this method just logs and returns.
        """
        print("ℹ️ build_model() called — no-op in runtime. Train and save a model using scripts/train_with_real_images.py")
        return None

    # ----------------- Image preprocessing & retrieval -----------------
    def preprocess_image(self, image_path):
        try:
            img = Image.open(image_path).convert('RGB').resize(IMAGE_SIZE)
            arr = np.array(img).astype('float32')
            arr = preprocess_input(arr)  # uses EfficientNet preprocessing
            return np.expand_dims(arr, axis=0)
        except Exception as e:
            print("Error preprocessing image:", e)
            return None

    def generate_recipe(self, image_path):
        """
        Main public entry:
          - Prefer retrieval from image index (nearest neighbor) if available.
          - Otherwise fall back to generative seq model if available.
          - Otherwise provide a simple fallback recipe.
        """
        # Try retrieval
        if self.embeddings is not None and self.meta is not None:
            img_arr = self.preprocess_image(image_path)
            if img_arr is not None:
                recipe = self.retrieve_nearest_recipe(img_arr, top_k=1)
                if recipe:
                    return recipe

        # Try generative model path (if seq model & tokenizer exist)
        if self.seq_model is not None and self.tokenizer is not None:
            try:
                recipe = self.generate_from_seq_model(image_path)
                if recipe:
                    return recipe
            except Exception as e:
                print("⚠️ Generative model failed:", e)

        # fallback heuristics
        return self.get_smart_recipe(image_path)

    def retrieve_nearest_recipe(self, image_array, top_k=1):
        """
        Compute embedding for image_array, compute cosine similarity with stored embeddings,
        and return the top result as a recipe dict.
        """
        try:
            vec = self.encoder.predict(image_array, verbose=0)  # shape (1, D)
            # normalize
            norm = np.linalg.norm(vec, axis=1, keepdims=True)
            norm[norm == 0] = 1.0
            vec = vec / norm

            # sims: dot product (embeddings already normalized in _load_index)
            sims = np.dot(self.embeddings, vec[0])  # shape (N,)
            best_idx = int(np.argmax(sims))
            best_score = float(sims[best_idx])
            best_meta = self.meta[best_idx] if self.meta else {}

            recipe = {
                'title': best_meta.get('title', 'Retrieved Recipe'),
                'ingredients': self._ensure_list(best_meta.get('ingredients')),
                'instructions': self._split_instructions(best_meta.get('instructions')),
                'cooking_time': best_meta.get('cooking_time', 'N/A'),
                'difficulty': best_meta.get('difficulty', 'N/A'),
                'source': f"Retrieval (score={best_score:.3f})"
            }
            return recipe
        except Exception as e:
            print("⚠️ Retrieval error:", e)
            return None

    # ----------------- Optional generative recipe (basic) -----------------
    def generate_from_seq_model(self, image_path, max_tokens=50):
        """
        Very small greedy generation using seq model if available.
        This implementation assumes a model that takes image features + input sequence.
        You may need to adapt based on your trained model architecture.
        """
        if self.seq_model is None or self.tokenizer is None:
            return None

        img_arr = self.preprocess_image(image_path)
        if img_arr is None:
            return None

        # Build image features using encoder (same as in training)
        img_feat = self.encoder.predict(img_arr, verbose=0)  # (1, D)
        # If your seq model expects a different sized image feature, adapt here.

        # start sequence with OOV or start token index 1 (depends on tokenizer)
        start_seq = np.zeros((1, 100), dtype='int32')  # default max length 100
        # fill iterative predictions (very basic greedy)
        generated = []
        for i in range(max_tokens):
            try:
                preds = self.seq_model.predict([img_arr, start_seq], verbose=0)
                # preds shape may be (1, seq_len, vocab) — pick position i
                pred_id = int(np.argmax(preds[0, i]))
                if pred_id == 0:
                    break
                word = self.tokenizer.index_word.get(pred_id, '')
                if not word:
                    break
                generated.append(word)
                if i + 1 < start_seq.shape[1]:
                    start_seq[0, i + 1] = pred_id
            except Exception as e:
                print("⚠️ Error during generation:", e)
                break

        return {
            'title': ' '.join(generated[:6]) or 'Generated Recipe',
            'ingredients': [],
            'instructions': [' '.join(generated)],
            'cooking_time': 'N/A',
            'difficulty': 'N/A',
            'source': 'Generative'
        }

    # ----------------- Utilities -----------------
    def _ensure_list(self, x):
        if isinstance(x, list):
            return x
        if not x:
            return []
        try:
            s = str(x).strip()
            if s.startswith('[') and s.endswith(']'):
                val = eval(s)   # ingredients often stored as "['a','b']"
                if isinstance(val, list):
                    return [str(v).strip() for v in val]
            parts = [p.strip() for p in re.split(r',|\n|;', s) if p.strip()]
            return parts
        except Exception:
            return [str(x)]

    def _split_instructions(self, instr):
        if isinstance(instr, list):
            return instr
        if not instr:
            return []
        s = str(instr)
        parts = [p.strip() for p in re.split(r'\n|\.{1,}|\r', s) if p.strip()]
        return parts

    def get_smart_recipe(self, image_path):
        # Minimal fallback
        return {
            'title': 'Sample Fallback Recipe',
            'ingredients': ['1 main ingredient', '1 cup water', 'salt to taste'],
            'instructions': ['Combine ingredients', 'Cook until done'],
            'cooking_time': 'N/A',
            'difficulty': 'Easy',
            'source': 'Fallback'
        }
