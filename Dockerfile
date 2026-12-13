# Not built or run yet: Docker is not installed on the development machine.

FROM node:24-alpine AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
# CPU wheels by default. compose.gpu.yaml switches to a CUDA index.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
WORKDIR /app
RUN pip install --no-cache-dir torch==2.14.1 torchvision==0.29.1 --index-url ${TORCH_INDEX}
COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install --no-cache-dir ".[api,onnx]"
COPY splits/ splits/
COPY --from=web /web/dist frontend/dist

# Models, data and results are mounted, never baked in: the MiT-B0 weights are non-commercial.
RUN useradd --create-home app && mkdir -p outputs checkpoints data && chown app outputs
USER app
EXPOSE 8000
HEALTHCHECK --start-period=60s CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/health')"]
# 0.0.0.0 is only inside the container. compose.yaml publishes the port on 127.0.0.1.
CMD ["python", "-m", "roadvision", "serve", "--host", "0.0.0.0"]
