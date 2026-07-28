
"""
Programa detector de sarcasmos en inglés hecho a partir del corpus de textos etiquetados: # Detector de Sarcasmos en inglés

En este ejercicio, haremos un detector de sarcasmos en inglés a partir de un corpus de texto  etiquetado disponible en Kaggle: https://www.kaggle.com/datasets/rmisra/news-headlines-dataset-for-sarcasm-detection?resource=download

Este programa se encarga de cargar el modelo del fichero y hacer predicciones
"""

##### Librerias y dependencias
import json
import sys
import string
import numpy as np
import time

import tensorflow as tf

from typing import List, Tuple, Dict, Set, Optional
from bs4 import BeautifulSoup
from pathlib import Path

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


from ai_edge_litert.interpreter import Interpreter, load_delegate


##### Constantes

# Path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE=f"{BASE_DIR}/data/Sarcasm_Headlines_Dataset.json"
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

    print("Cargando modelo en la Google Coral TPU a través de TensorFlow...")

    try:
        edge_tpu_delegate = load_delegate(
            '/usr/lib/x86_64-linux-gnu/libedgetpu.so.1',
            options={}
        )
    
        # 4. Inicializar el Intérprete de TensorFlow Lite pasándole el delegado
        #    interpreter = tf.lite.Interpreter( # tf.ñlite.Interpreter está DEPRECATED
        interpreter = Interpreter(
            model_path=MODEL_TFLITE_FILE,
            experimental_delegates=[edge_tpu_delegate]
        )
        interpreter.allocate_tensors()
        print("¡Modelo cargado y tensores asignados con éxito!")

    except ValueError as e:
        print("\n[ERROR] Falló la comunicación con el hardware de la Coral.")
        print("Detalles:", str(e))
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Ocurrió un problema inesperado al inicializar TensorFlow: {str(e)}")
        print(e)
        sys.exit(1)


    # Obtener los detalles de los tensores de entrada y salida
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    sentence = 'Obama is the best president'
    padded = sentence_to_sequence("I think Obama is a good president")

    # Lagoogle tpu opera en int8 y la entrada es float por lo que 
    input_data = padded.astype(np.float32)
    # Pasamos los datos preprocesados al tensor de entrada
    interpreter.set_tensor(input_details[0]['index'], input_data)

    # 6. ¡EJECUTAR EL CÁLCULO EN LA CORAL TPU!
    print("Enviando cálculos matemáticos a la TPU...")
    inicio = time.perf_counter()
    interpreter.invoke()
    fin = time.perf_counter()

    # 7. Procesar y extraer los resultados
    output_data = interpreter.get_tensor(output_details[0]['index'])[0]
    top_index = np.argmax(output_data)  # Buscamos la predicción con mayor confianza


    # Exportamos el modelo.
    # Predicciones...
    #padded = sentence_to_sequence("I think Obama is a good president")
    #padded = sentence_to_sequence("granny starting to fear spiders in the garden mutgh be real")     
    #print(model.predict(padded))
    print (f"FINAL")