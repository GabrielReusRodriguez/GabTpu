FROM ubuntu:22.04

ARG DEBIAN_FRONTEND=noninteractive
ARG LIBEDGETPU_TAG=16.0TF2.19.1-1
ARG LIBEDGETPU_VER=16.0tf2.19.1-1
ARG GH_RELEASE=https://github.com/feranick/libedgetpu/releases/download/${LIBEDGETPU_TAG}

RUN apt-get update && apt-get install -y \
    python3 python3-pip python3-venv python3-dev \
    libusb-1.0-0-dev libabsl-dev git wget udev \
    && rm -rf /var/lib/apt/lists/*

RUN wget ${GH_RELEASE}/libedgetpu1-std_${LIBEDGETPU_VER}.ubuntu22.04_amd64.deb && \
    wget ${GH_RELEASE}/libedgetpu-dev_${LIBEDGETPU_VER}.ubuntu22.04_amd64.deb && \
    dpkg -i libedgetpu1-std_${LIBEDGETPU_VER}.ubuntu22.04_amd64.deb && \
    dpkg -i libedgetpu-dev_${LIBEDGETPU_VER}.ubuntu22.04_amd64.deb && \
    rm -f *.deb

ENV VIRTUAL_ENV=/opt/venv
RUN python3 -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

COPY test/t1/requirements.txt /tmp/requirements-t1.txt
COPY test/t2/requirements.txt /tmp/requirements-t2.txt
RUN pip install --upgrade pip && \
    pip install -r /tmp/requirements-t1.txt -r /tmp/requirements-t2.txt
