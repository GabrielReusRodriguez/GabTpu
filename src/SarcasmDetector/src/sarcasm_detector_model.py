
"""
Programa detector de sarcasmos en inglés hecho a partir del corpus de textos etiquetados: # Detector de Sarcasmos en inglés

Haremos un detector de sarcasmos en inglés a partir de un corpus de texto  etiquetado disponible en Kaggle: https://www.kaggle.com/datasets/rmisra/news-headlines-dataset-for-sarcasm-detection?resource=download

Este programa se encarga de compilar el modelo y guardarlo a disco

"""

##### Librerias y dependencias
import json
import sys
import string
import numpy as np

import tensorflow as tf

from typing import List, Tuple, Dict, Set, Optional
from bs4 import BeautifulSoup
from pathlib import Path

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

##### Constantes

# Path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE=f"{BASE_DIR}/data/Sarcasm_Headlines_Dataset.json"
MODEL_KERAS_FILE=f"{BASE_DIR}/model/sarcasm_detector.keras"
MODEL_TFLITE_FILE=f"{BASE_DIR}/model/sarcasm_detector.tflite"

# Text
STOPWORDS_LIST = ENGLISH_STOP_WORDS
PUNCTUATION_TR_TABLE = str.maketrans('','',string.punctuation)

# ML
TRAINING_SIZE= 23000
VOCABULARY_SIZE = 20000
OOV_TOKEN=  '<OOV>'

##### Variables globales
sentences = []
labels = []
urls = []

training_sentences = None
testing_sentences = None
training_labels = None
testing_sentences = None

tokenizer:Tokenizer = None

##### Funciones

# Inicializaciones...

def init_arch()->None:
    global tokenizer 
    tokenizer = Tokenizer(num_words = VOCABULARY_SIZE, oov_token = OOV_TOKEN)

# Carga del corpus de texto
def load_datasore(filename: str) -> List[dict]:
    datastore = []
    try:
        with open(DATA_FILE, 'r', encoding = 'UTF-8') as f:
            for linea in f:
                # Ignoramos las líneas vacias.
                if linea.strip():
                    datastore.append(json.loads(linea))
    except IOError as err:
        print(f"ERROR opening datastore: {DATA_FILE}: {str(err)}")
        sys.exit(0)
    except Exception as err:
        # Unknown error
        print(f"ERROR Unknown error opening datastore: {DATA_FILE}: {str(err)}")
        sys.exit(0)
    return datastore

def preprocess_sentence(sentence: str) -> str:

    new_sentence = sentence

    # Convertimos a  lowcase
    new_sentence = new_sentence.lower()

    # Añadimos un epsacio entre los signos de puntuaciones para los casos he/him => he / him
    new_sentence = new_sentence.replace(',', ' , ')
    new_sentence = new_sentence.replace('.',' . ')
    new_sentence = new_sentence.replace('-', ' - ')
    new_sentence = new_sentence.replace('/', ' / ')

    # Eliminamos los TAGs HTML
    soup = BeautifulSoup(new_sentence, features="html.parser")
    new_sentence = soup.get_text()

    # Partimos la frase en palabras
    words = new_sentence.split()
    filtered_sentence = ""
    for word in words:
        word.translate(PUNCTUATION_TR_TABLE)
        if word not in STOPWORDS_LIST:
            filtered_sentence = filtered_sentence + word + " "
    return filtered_sentence

# Prepara y limpia el corpus
def prepare_data(data: List[dict])-> Tuple[List[str]]:
    # Procesamos el corpus.
    for item in data:
        sentence = preprocess_sentence(item['headline'])
        # Tengo la frase tratada, la añado
        sentences.append(sentence)
        labels.append(item['is_sarcastic'])
        urls.append(item['article_link'])
    return sentences, labels, urls


# Funcion para obtener un trozo de los datos. ( se usará para obtener el training set y el test set)
def get_sublist(data:List[str], init: Optional[int] = None, final: Optional[int] = None) -> List[str]:

    if init is None:
        if final is None:
            return data[:]
        else:
            return data[:final]
    else:
        if final is None:
            return data[init:]
        else:
            if init > final:
                raise ValueError("Init is greater than Final")
            return data[init:final] 

# Función que tokeniza , obtiene las secuencias de tokens  y les aplica padding
def get_sequences(sentences:List[str])-> List[int]:
    # Obtengo el listado de tokens.
    tokenizer.fit_on_texts(sentences)
    sequences = tokenizer.texts_to_sequences(sentences)
    # Tengo las secuencias de tokens, aplico el padding para que todo el corpus tenga el mismo tamanyo.
    padded = pad_sequences(sequences, padding = 'post')
    return padded

# Funcion para traducir una frase a secuencia
def sentence_to_sequence(sentence: str) -> List[int]:
    sequences = tokenizer.texts_to_sequences([sentences])
    padded = pad_sequences(sequences, padding = 'post')
    return padded


##### Programa principal.
#------------------------------------------------------------------------------------

if __name__ == "__main__":
    init_arch()
    datastore = load_datasore(filename= DATA_FILE)

    sentences, labels, urls = prepare_data(data= datastore)
    
    # Obtengo los sets de entreno
    try:
        training_sentences = get_sublist(data = sentences, final= TRAINING_SIZE)
        training_labels = get_sublist(data = labels, final = TRAINING_SIZE)
    except ValueError as err:
        print(f"Error obteniendo el subset de entreno: {str(err)}")
        sys.exit(0)

    # Obtengo los sets de validación.
    try:
        testing_sentences = get_sublist(data = sentences, init= TRAINING_SIZE)
        testing_labels = get_sublist(data = labels, init = TRAINING_SIZE)
    except ValueError as err:
        print(f"Error obteniendo el subset de entreno: {str(err)}")
        sys.exit(0)

    # Tokenizo y genero las secuencias de tokens de lsa frases.

    training_sequences = get_sequences(sentences=training_sentences)
    testing_sequences = get_sequences(sentences=testing_sentences)

    # Transforma los sets a  formato numpy que es el que usa tensorflow para entrenar
    trainning_data = np.array(training_sequences)
    trainning_labels = np.array(training_labels)
    testing_data = np.array(testing_sequences)
    testing_labels = np.array(testing_labels)

    """
        Inicializo el modelo.
            1. tf.keras.layers.Embedding(10000,16)
                Inicializa un array con n dimensiones para cada palabra, en el ejemplo generaría 10000 arrays con 16 dimensiones cada una.
                Durante el aprendizaje, cada dimension irá aprendiendo a trabes de backpropagation a medida que la red neuronal aprende haciendo match de 
                    los datos de entreno a sus etiquetas.
        Creamos una capa de embedding que buscará un vector de 16 
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(len(tokenizer.word_counts),16),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(24, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])

    model.compile(  
                    loss = 'binary_crossentropy', 
                    optimizer = 'adam',
                    metrics = ['accuracy']
                )

    # Entreno el modelo
    history = model.fit(    
                            trainning_data,
                            trainning_labels,
                            epochs = 10,
                            batch_size = 32,
                            validation_data = (testing_sequences, testing_labels)
                        )
    model.save(MODEL_KERAS_FILE)
    # Lo guardo en formato tflite
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()

    # Guardar el modelo .tflite
    with open(MODEL_TFLITE_FILE, 'wb') as f:
        f.write(tflite_model)
    
    # Exportamos el modelo.
    # Predicciones...
    #padded = sentence_to_sequence("I think Obama is a good president")
    #padded = sentence_to_sequence("granny starting to fear spiders in the garden mutgh be real")     
    #print(model.predict(padded))
    print (f"FINAL")