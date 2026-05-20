#!/bin/env bash

TENSORFLOW_GIT_URL='https://github.com/tensorflow/tensorflow.git'
LIBEDGETPU_GIT_URL='https://github.com/feranick/libedgetpu.git'
HOME_PATH=~/Dev/GabTpu/
BUILD_FOLDER=${HOME_PATH}/libs/
OUTPUT_FOLDER=${HOME_PATH}/output/

# Construimos la carpeta output
rm -rf ${OUTPUT_FOLDER}
mkdir -p ${OUTPUT_FOLDER}

# Construimos la carpeta lib
rm -rf ${BUILD_FOLDER}
mkdir -p ${BUILD_FOLDER}

cd ${BUILD_FOLDER}

git clone ${LIBEDGETPU_GIT_URL}
cd libedgetpu

sudo DOCKER_CPUS="k8" DOCKER_IMAGE="ubuntu:22.04" DOCKER_TARGETS=libedgetpu make docker-build

debuild -us -uc -tc -b -a amd64 -d

sudo mv ${BUILD_FOLDER}/lib*.deb  ${OUTPUT_FOLDER}
sudo mv ${BUILD_FOLDER}/lib*.build ${OUTPUT_FOLDER}
sudo mv ${BUILD_FOLDER}/lib*.changes ${OUTPUT_FOLDER}
sudo mv ${BUILD_FOLDER}/lib*.buildinfo ${OUTPUT_FOLDER}
sudo chown -R $USER:$USER ${OUTPUT_FOLDER}

#sudo dpgkg -i paquete.