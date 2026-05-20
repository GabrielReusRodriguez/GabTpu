#!/bin/env bash

# Instalamos las dependencias
sudo apt update

# recomiendan docker.io pero con docker creo que funciona.

#                libflatbuffers-dev \

sudo apt -y install \
                libabsl-dev \
                libusb-1.0-0-dev \
                docker-ce \
                devscripts \
                debhelper
