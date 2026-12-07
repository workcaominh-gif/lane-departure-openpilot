# Image for running TwinLiteNet+ (lane model) on videos: linux/arm64, CPU only.
#   docker build --platform linux/arm64 -t ldw-perception edge/ldw
# Versions are those the evaluation used (torch 2.5.1 CPU, onnxruntime 1.20.1, numpy 1.26.4, opencv 4.10).
FROM python:3.11-slim
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir onnxruntime==1.20.1 numpy==1.26.4 opencv-python-headless==4.10.0.84 matplotlib==3.9.2
# Code is mounted read-only at /repo, the TwinLiteNet+ code and weights at /lane (read-only), data at /data.
ENV MPLCONFIGDIR=/tmp/mpl
WORKDIR /repo
