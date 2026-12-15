# syntax=docker/dockerfile:1
# steel-yield-ai: lightweight CPU image for yield-strength prediction and micrograph QC on local data.
# No CUDA / PyTorch: training (03/04/06/07) needs the full WSL environment, not this image.
#
#   docker build -t steel-yield-ai .
#   docker run --rm steel-yield-ai                                  # predict.py --help
#   docker run --rm --network none steel-yield-ai python src/predict.py --composition examples/example_9cr_alloy.json -t 24 600
#   docker run --rm --network none -v /lab/micrographs:/data:ro steel-yield-ai python src/qc_folder.py /data > qc.csv
#   docker run --rm -p 127.0.0.1:8501:8501 steel-yield-ai streamlit run app.py --server.address=0.0.0.0
# Full copy-paste commands: CONTRIBUTING_DATA.md, "Run locally with Docker".
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_HEADLESS=true

# No apt packages: opencv-python-headless (no GUI -> no libGL/GLib), xgboost-cpu (libgomp), scipy (OpenBLAS) and
# pyarrow bundle their native libs. A runtime trace (LD_DEBUG=files) of predict + QC + app import loaded only
# glibc, libgcc, libstdc++, zlib and CPython's own libs, all present in python:3.12-slim.
WORKDIR /app
COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt

# code, shipped models and reports are root-owned (read-only for the app user);
# only /app/data is writable (predict.py --image writes its overlay to data/overlays/predict/, gone with --rm)
COPY src/ src/
COPY models/ models/
COPY examples/ examples/
COPY reports/ reports/
COPY app.py CONTRIBUTING_DATA.md ./
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin steel \
 && mkdir -p /app/data/overlays /data \
 && chown -R steel:steel /app/data

USER steel
EXPOSE 8501
CMD ["python", "src/predict.py", "--help"]
