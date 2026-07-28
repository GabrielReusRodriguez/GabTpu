import sys
from pathlib import Path

import tensorflow as tf
import tensorflow_datasets as tfds

from tensorflow import keras
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

BASE_DIR = Path(__file__).resolve().parent
SENTENCES_FILE='./data/frases.txt'

DATA_FOLDER = BASE_DIR.parent / "data" / "textos.txt"

# Usamos un dataset de imdb.
imdb_sentences = []
#train_data = tfds.as_numpy(tfds.load('imdb_reviews', split='train'))

#train_data = tfds.load('imdb_reviews', split='train').as_numpy()
imdbReviews = tfds.load('imdb_reviews', split='train')

print(f"IMDB : {imdbReviews}")

#train_data = tfds.text.IMDBReviews

#for item in train_data:
#    imdb_sentences.append(str(item['text']))