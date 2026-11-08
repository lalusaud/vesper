FROM node:22-bookworm-slim AS node-runtime

ARG BASE_IMAGE=node:22-bookworm-slim
FROM ${BASE_IMAGE}

ARG INSTALL_PYTHON=1
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && \
    if [ "$INSTALL_PYTHON" = "1" ]; then \
      apt-get install -y --no-install-recommends ca-certificates ffmpeg git python3 python3-pip python3-venv; \
    else \
      apt-get install -y --no-install-recommends ca-certificates ffmpeg git && \
      command -v python3 && python3 -m venv --help >/dev/null; \
    fi && \
    rm -rf /var/lib/apt/lists/*

# NVIDIA's PyTorch container images provide Python and CUDA but not Node.js.
# Copy just the Node runtime and npm, leaving their Python/CUDA environment intact.
COPY --from=node-runtime /usr/local/bin/node /usr/local/bin/node
COPY --from=node-runtime /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/npm
RUN ln -sf ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -sf ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx

WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --ignore-scripts
COPY . .

ENV VESPER_WEB_HOST=0.0.0.0
EXPOSE 5174
CMD ["npm", "run", "web"]
