#!/bin/env bash

# Descargar el modelo compilado para Edge TPU
wget https://github.com/google-coral/edgetpu-models/raw/master/ssd_mobilenet_v2_coco_quant_edgetpu.tflite

# Descargar el archivo de etiquetas
wget https://github.com/google-coral/edgetpu-models/raw/master/labels.txt