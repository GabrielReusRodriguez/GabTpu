import sys
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

BASE_DIR = Path(__file__).resolve().parent
SENTENCES_FILE='./data/frases.txt'

DATA_FOLDER = BASE_DIR.parent / "data" / "textos.txt"

# Cargamos las frases de ejemplo
try:
    with open(DATA_FOLDER, 'r') as f:
        sentences = f.readlines()
except IOError as err:
    print(f"Error al abrir el fichero {SENTENCES_FILE}: {err.strerror}")
    sys.exit()
except: 
    print (f"Unexpected error.")
    sys.exit()

# Tokenización
# Instancimamos el tokenizer con el número máximo de palabras que soportará.
tokenizer = Tokenizer(num_words = 100, oov_token='<OOV>')
# Le pasamos las frases para que obtenga los tokens numerados.
tokenizer.fit_on_texts(sentences)
# Obtenemos el word_index, el diccionario de palabras con su índice 
word_index = tokenizer.word_index

# Opcional: Creo el diccionario para que dado un id de token, obtener el literal
dictionary = {v: k for k, v in word_index.items()}

# Obtiene la secuencia de tokens teniendo en cuenta el indice de tokens generado previamente.
sequences = tokenizer.texts_to_sequences(sentences)

post_padded = pad_sequences(sequences, padding = 'post', maxlen=10, truncating = 'post')
pre_padded = pad_sequences(sequences, padding = 'pre', maxlen=10, truncating = 'pre')

print(f"post_padded: {post_padded}\n\n\n")
print(f"post_padded: {pre_padded}\n\n\n")