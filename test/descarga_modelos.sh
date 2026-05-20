#!/bin/env bash 

# Crear una carpeta para los recursos
mkdir -p modelos
cd modelos

# Descargar el modelo MobileNet V2 compilado para la Edge TPU
wget https://github.com/google-coral/edgetpu/raw/master/test_data/mobilenet_v2_1.0_224_quant_edgetpu.tflite

# Descargar las etiquetas de ImageNet (las categorías que reconoce)
wget https://github.com/google-coral/edgetpu/raw/master/test_data/imagenet_labels.txt

# Volver a la carpeta principal de tu proyecto
cd ..