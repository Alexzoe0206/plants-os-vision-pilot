# Plants OS training/evaluation image (GPU). Built and pushed to GHCR by .github/workflows/ci.yml on every push to main.
# Run on a GPU host:  docker run --gpus all --rm ghcr.io/alexzoe0206/plants-os-vision-pilot:latest python3 vlm/vlm_pilot.py all --out /out --cache /cache
FROM pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
RUN TV=$(python -c "import torch;print(torch.__version__.split('+')[0])") && \
    pip install "torch==${TV}" transformers peft accelerate pillow numpy && \
    python -c "import torch, transformers, peft; print(torch.__version__, transformers.__version__, peft.__version__)"
WORKDIR /workspace/plants-os
COPY . .
RUN python3 tests/check_repo.py
CMD ["python3", "vlm/vlm_pilot.py", "--help"]
