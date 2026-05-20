# GabTpu
Proyecto para desplegar google Coral TPU usb y tener la operativa.  Para simplificar la compilación y no modificar el sistema host con dependencias
y versiones de librerias determinadas, se compilará con la opción de Docker, generaremos unos ficheros .deb  que posterioremente instalaremos.

Probado bajo Ubuntu 22.04 con procesador de la familia AMD64

## Dependencias para la instalación
Las dependencias detectadas y que requieren ser instaladas para realizar la instalación son:
    - libabsl-dev
    - libusb-1.0-0-dev
    - docker-ce
    - devscripts
    - debhelper
Se pueden instalar con el script  install_deps.sh de la carpeta dependencies.

## Repositorios
Existen dos repositorios importantes
    - tensorflow: libreria c++/python
    - libedgetpu: libreria para acceder y mandar trabajos al tpu.
Para la instalación solo usaremos el de libedgetpu.

### Repositorio tensorflow
Es la libreria que utiliza implementa tensorflow de Google, la que realiza los cálculos e inferencias.
El repositorio oficial es: 
https://github.com/tensorflow/tensorflow.git

### Repositorio libedgetpu
Es la librería que interactua con la TPU.

## Instalación y deploy
Estas son las instrucciones para instalar Google Coral

### Primero comprobamos  que detecte la conexión
```bash
lsusb 
```

De los resultados que nos da,  buscamos un dispositivo llamado Global Unichip Corp.

### Instalamos las Dependencias
Instalamos las dependencias con el script 
```bash
./dependencies/install_deps.sh
```

### Compilamos la libreria libedgetpu
Posteriormente ejecutamos el script que nos clonará el repositorio, compilará con Docker y generará los ficheros .deb en la carpeta output para que  instalemos.
```bash
./compilation/docker.sh
```
Si todo ha ido bien, se habrá generado la carpeta output con los ficheros .deb para que los instalemos . Aquí deberemos elegir que libreria queremos usar, 
    - la std: que no sobrecarga la tpu, no tiene tanta potencia pero se caliente menos
    - la max: que carga al máximo la tpu con riesgo de sobrecalentamiento si no está con refrigeración.


### Instalamos la libreria lbedgetpu
Para instalarla, en ubuntu la podemos instalar con dpkg
```bash
sudo dpkg -i ./output/libedgetpu1-std_xxxx_amd64.deb
```

## Pruebas
Para probar si funciona correctamente, tenemos un pequeño script en la carpeta test.

### Creamos un entorno python virtual
Para poder tener las dependencias de python separadas.
```bash
python3 -m venv ./test/.venv
```
### Instalamos las dependencias python
```bash
./test/.venv/bin/pip install -r requirements.txt
```
### Descargamos el modelo ml.
Tenemos un script que descarga un modelo de ml para detectar animales en  imágenes y las etiquetas.
```bash
./test/descarga_modelos.sh
```

### Descargamos una imagen de ejemplos
Tenemos otro script que descarga una imágen para enviarla al modelo y haga predicción.
```bash
./test/descarga_img.sh
```

### Ejecutar prueba
Ya nos queda tan solo ejecutar el program test.py que hará una inferencia para decidir si la imágen que le pasamos.
NOTA: seguramente nos pida ejecutar como root (sudo) para poder enviarle cálculos a la tpu.
```bash
sudo ./test/.venv/bin/python3 ./test/test.py
```

El código de ejemplo es:
```python
import time
import numpy as np
from PIL import Image
# Cambiamos la importación al ecosistema completo de TensorFlow
import tensorflow as tf

# 1. Rutas de los archivos (ajustadas a tu carpeta 'test')
MODEL_PATH = "modelos/mobilenet_v2_1.0_224_quant_edgetpu.tflite"
LABEL_PATH = "modelos/imagenet_labels.txt"
IMAGE_PATH = "imgs/ave.jpg"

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
    interpreter = tf.lite.Interpreter(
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
    img = Image.open(IMAGE_PATH).resize((input_shape[2], input_shape[1]))
    input_data = np.expand_dims(img, axis=0).astype(np.uint8)
except FileNotFoundError:
    print(f"Error: No se encontró la imagen de prueba en '{IMAGE_PATH}'.")
    exit(1)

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

# Mostrar resultados por consola
print("\n" + "="*30)
print("       RESULTADOS DE LA CORAL TPU")
print("="*30)
print(f"Predicción: {labels[top_index]} (Índice: {top_index})")
print(f"Puntuación de confianza (0-255): {output_data[top_index]}")
print(f"Tiempo de cálculo puro en la TPU: {(fin - inicio) * 1000:.2f} ms")
print("="*30)
```
## TO-DO
Queda pendiente hacer el script de compilación SIN Docker.
