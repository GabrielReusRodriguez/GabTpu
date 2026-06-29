# Main Image
FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
ARG LIBEDGETPU_TAG=16.0TF2.19.1-1
ARG LIBEDGETPU_VER=16.0tf2.19.1-1
#ARG GH_RELEASE=https://github.com/feranick/libedgetpu/releases/download/${LIBEDGETPU_TAG}
ARG GH_RELEASE=https://github.com/feranick/libedgetpu/releases/download/16.0TF2.19.1-1/libedgetpu-dev_16.0tf2.19.1-1.trixie_amd64.deb


RUN apt-get update && apt-get install -y \
    python3 python3-pip python3-venv python3-dev \
    libusb-1.0-0-dev libabsl-dev git wget udev \
    && rm -rf /var/lib/apt/lists/*

RUN wget https://github.com/feranick/libedgetpu/releases/download/16.0TF2.19.1-1/libedgetpu-dev_16.0tf2.19.1-1.trixie_amd64.deb -O /tmp/libedgetpu-dev.deb
RUN wget https://github.com/feranick/libedgetpu/releases/download/16.0TF2.19.1-1/libedgetpu1-std_16.0tf2.19.1-1.trixie_amd64.deb -O /tmp/libedgetpu1-std.deb
#RUN wget https://github.com/feranick/libedgetpu/releases/download/16.0TF2.19.1-1/libedgetpu1-std_16.0tf2.19.1-1.trixie_amd64.deb -O /tmp/libedgetpu1-std.deb

RUN apt-get install -y /tmp/libedgetpu*.deb 

#RUN wget ${GH_RELEASE}/libedgetpu1-std_${LIBEDGETPU_VER}.ubuntu22.04_amd64.deb && \
#    wget ${GH_RELEASE}/libedgetpu-dev_${LIBEDGETPU_VER}.ubuntu22.04_amd64.deb && \
#    dpkg -i libedgetpu1-std_${LIBEDGETPU_VER}.ubuntu22.04_amd64.deb && \
#    dpkg -i libedgetpu-dev_${LIBEDGETPU_VER}.ubuntu22.04_amd64.deb && \
#    rm -f *.deb

ENV VIRTUAL_ENV=/opt/venv
RUN python3 -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

COPY /dependencies/requirements.txt /tmp/requirements.txt
RUN pip install --upgrade pip && \
    pip install -r /tmp/requirements.txt
