import sys
import time
import numpy as np
from PIL import Image
# Cambiamos la importación al ecosistema completo de TensorFlow
import tensorflow as tf
from ai_edge_litert.interpreter import Interpreter


# 1. Rutas de los archivos (ajustadas a tu carpeta 'test')
MODEL_PATH = "modelos/mobilenet_v2_1.0_224_quant_edgetpu.tflite"
LABEL_PATH = "modelos/imagenet_labels.txt"
#IMAGE_PATH = "imgs/ave.jpg"
#IMAGE_PATH = "imgs/pelota.jpg"
IMAGE_PATH = "imgs/pelota_golf.jpg"


# Obtengo el primer parámetro que será la imagen y le doy valor.

if len(sys.argv) < 2:
    img_path = IMAGE_PATH
else:
    img_path = sys.argv[1]


# 2. Cargar las etiquetas de texto de ImageNet
try:
    with open(LABEL_PATH, 'r') as f:
        labels = [line.strip() for line in f.readlines()]
except FileNotFoundError:
    print(f"Error: No se encontró el archivo de etiquetas en {LABEL_PATH}")
    exit(1)

print("Cargando modelo en la Google Coral TPU a través de TensorFlow...")

try:
    # 3. Forzar la carga del delegado usando la API experimental de TensorFlow.
    # Pasamos un diccionario de configuración vacío '{}' para forzar la inicialización limpia del driver.
    edge_tpu_delegate = tf.lite.experimental.load_delegate(
        '/usr/lib/x86_64-linux-gnu/libedgetpu.so.1',
        options={}
    )
    
    # 4. Inicializar el Intérprete de TensorFlow Lite pasándole el delegado
    #    interpreter = tf.lite.Interpreter( # tf.ñlite.Interpreter está DEPRECATED
    interpreter = Interpreter(
        model_path=MODEL_PATH,
        experimental_delegates=[edge_tpu_delegate]
    )
    interpreter.allocate_tensors()
    print("¡Modelo cargado y tensores asignados con éxito!")

except ValueError as e:
    print("\n[ERROR] Falló la comunicación con el hardware de la Coral.")
    print("Detalles:", e)
    exit(1)
except Exception as e:
    print("\n[ERROR] Ocurrió un problema inesperado al inicializar TensorFlow:")
    print(e)
    exit(1)

# Obtener los detalles de los tensores de entrada y salida
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# 5. Preprocesar la imagen (MobileNet V2 requiere 224x224 píxeles en formato UINT8)
try:
    input_shape = input_details[0]['shape']  # [1, 224, 224, 3]
    img = Image.open(img_path).resize((input_shape[2], input_shape[1]))
    input_data = np.expand_dims(img, axis=0).astype(np.uint8)
except FileNotFoundError:
    print(f"Error: No se encontró la imagen de prueba en '{IMAGE_PATH}'.")
    exit(1)

# Pasamos los datos preprocesados al tensor de entrada
interpreter.set_tensor(input_details[0]['index'], input_data)

# 6. ¡EJECUTAR EL CÁLCULO EN LA CORAL TPU!
#print("Enviando cálculos matemáticos a la TPU...")
#
# Le damos un pequeño calentamiento o reintento por si el USB se reconecta internamente
#for intento in range(2):
#    try:
#        inicio = time.perf_counter()
#        interpreter.invoke()
#        fin = time.perf_counter()
#        print(f"¡Éxito en el intento {intento + 1}!")
#        break
#    except RuntimeError as e:
#        if intento == 0:
#            print("[Aviso] La Coral parece haberse reiniciado. Esperando 2 segundos para reintentar...")
#            time.sleep(2)
#            # Volvemos a asignar los tensores por si el hardware se limpió
#            interpreter.allocate_tensors()
#            interpreter.set_tensor(input_details[0]['index'], input_data)
#        else:
#            print("\n[ERROR CRÍTICO] El hardware de la Coral se niega a procesar los operadores.")
#            print("Detalles del fallo:", e)
#            exit(1)

# 6. ¡EJECUTAR EL CÁLCULO EN LA CORAL TPU!
print("Enviando cálculos matemáticos a la TPU...")
inicio = time.perf_counter()
interpreter.invoke()
fin = time.perf_counter()

# 7. Procesar y extraer los resultados
output_data = interpreter.get_tensor(output_details[0]['index'])[0]
top_index = np.argmax(output_data)  # Buscamos la predicción con mayor confianza

# Mostrar resultados por consola
print("\n" + "="*30)
print("       RESULTADOS DE LA CORAL TPU")
print("="*30)
print(f"Predicción: {labels[top_index]} (Índice: {top_index})")
print(f"Puntuación de confianza (0-255): {output_data[top_index]}")
print(f"Tiempo de cálculo puro en la TPU: {(fin - inicio) * 1000:.2f} ms")
print("="*30)