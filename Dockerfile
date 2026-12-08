# Multi-stage CUDA 12.6 lean offline batch image for Zyphra/ZONOS3-Mini (code MIT, weights Apache-2.0)
# Override CUDA_ARCH for your GPU, e.g.:
#   RTX 40xx / NVIDIA L4 (Ada):  --build-arg CUDA_ARCH=89-real  (default)
#   RTX 30xx (Ampere):           --build-arg CUDA_ARCH=86-real
#   A100 (Ampere):               --build-arg CUDA_ARCH=80-real
#   H100 (Hopper):               --build-arg CUDA_ARCH=90-real
#   Multi-arch (30xx/40xx/H100): --build-arg CUDA_ARCH="80;86;89;90"
FROM nvidia/cuda:12.6.3-devel-ubuntu24.04 AS builder

ARG CUDA_ARCH=89-real
ARG ZONOS3_COMMIT=a50e14117d99181ba7f28047b451ba03ba1a09a9
# ZAC decoder variant: 'full' (pre-packed 80-layer zac-full.gguf, default) or 'keep2' (pre-packed 10-layer zac-keep2.gguf)
ARG ZAC_VARIANT=full
ARG HF_GGUF_REPO=HectorRguez/ZONOS3-Mini-Batch-GGUF

ENV DEBIAN_FRONTEND=noninteractive
RUN rm -f /etc/apt/sources.list.d/cuda*.list /etc/apt/sources.list.d/nvidia*.list \
    && apt-get update && apt-get install -y --no-install-recommends \
    git cmake build-essential curl ca-certificates pkg-config libssl-dev python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Rust toolchain for third_party/zyphra-textnorm
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
ENV PATH="/root/.cargo/bin:${PATH}"

# Clone Zyphra/ZONOS3-Mini (MIT) at a pinned commit + required submodules only
WORKDIR /src
RUN git init zonos3 \
    && cd zonos3 \
    && git remote add origin https://github.com/Zyphra/ZONOS3-Mini.git \
    && git fetch --depth 1 origin "${ZONOS3_COMMIT}" \
    && git checkout FETCH_HEAD \
    && git submodule update --init --depth 1 servers/ggml/ggml third_party/zyphra-textnorm

# Apply the L4 throughput patch (batch driver support, GPU sampler, fused CUDA kernels; see cpp/)
COPY cpp/optimize.patch /src/optimize.patch
COPY cpp/zonos3-prepack.cpp /src/zonos3/servers/ggml/src/zonos3-prepack.cpp
RUN cd /src/zonos3 && git apply /src/optimize.patch && touch servers/ggml/src/zonos3-prepack.cpp servers/ggml/src/zonos3-batch.cpp

# Build ggml-cuda, zyphra-textnorm, and core lib (variant-independent layer shared by full & keep2 caches)
WORKDIR /src/zonos3/servers/ggml
RUN cmake -B build \
      -DCMAKE_BUILD_TYPE=Release \
      -DZONOS3_BATCH_ONLY=ON \
      -DBUILD_SHARED_LIBS=OFF \
      -DGGML_NATIVE=OFF \
      -DGGML_CUDA=ON \
      -DGGML_CUDA_GRAPHS=ON \
      -DGGML_CUDA_NCCL=OFF \
      -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
      -DCMAKE_C_FLAGS="-O3 -march=x86-64-v3" \
      -DCMAKE_CXX_FLAGS="-O3 -march=x86-64-v3" \
    && cmake --build build --target zonos3-batch-core -j"$(nproc)"

# Download pre-converted F16 backbone + pre-packed ZAC GGUF from HF_GGUF_REPO,
# all 27 official voice .codes.npy references from Zyphra/ZONOS3-Mini, and pack steer.gguf (no PyTorch).
COPY scripts/pack_steer_gguf.py /src/pack_steer_gguf.py
RUN pip3 install --no-cache-dir --break-system-packages "huggingface_hub>=0.25" gguf==0.19.0 numpy \
    && mkdir -p /models/gguf/voices /models-raw \
    && HF_GGUF_REPO="${HF_GGUF_REPO}" ZAC_VARIANT="${ZAC_VARIANT}" python3 -c "import os; from huggingface_hub import hf_hub_download, snapshot_download; repo=os.environ['HF_GGUF_REPO']; zac=f'zac-{os.environ[\"ZAC_VARIANT\"]}.gguf'; [hf_hub_download(repo, f, local_dir='/models/gguf') for f in ('backbone-f16.gguf', zac)]; snapshot_download('Zyphra/ZONOS3-Mini', local_dir='/models-raw', allow_patterns=['gguf/voices/**/*.codes.npy'])" \
    && cp -a /models-raw/gguf/voices/. /models/gguf/voices/ \
    && python3 /src/pack_steer_gguf.py /src/zonos3/assets/steering/studio_bundle_mect60k_x10.json -o /models/gguf/steer.gguf \
    && rm -rf /models-raw \
    && ls -lh /models/gguf/ && find /models/gguf/voices -name '*.codes.npy' | sort | wc -l

# Build lean zonos3-batch driver (isolated layer for fast incremental rebuilds)
COPY cpp/zonos3-batch.cpp /src/zonos3/servers/ggml/src/zonos3-batch.cpp
RUN touch /src/zonos3/servers/ggml/src/zonos3-batch.cpp \
    && cmake --build build --target zonos3-batch -j"$(nproc)" \
    && strip build/zonos3-batch

# Collect ONLY the minimal CUDA shared libraries linked by zonos3-batch (libcuda.so.1 comes from host driver)
RUN mkdir -p /cuda-libs \
    && ldd build/zonos3-batch \
    && cp -a /usr/local/cuda/lib64/libcudart.so.12* /usr/local/cuda/lib64/libcublas.so.12* /usr/local/cuda/lib64/libcublasLt.so.12* /cuda-libs/ \
    && ls -lh /cuda-libs/

# License texts for the code and weights the image ships
COPY LICENSE /licenses/
RUN cd /src/zonos3 && mkdir -p /licenses/zonos3-mini /licenses/ggml /licenses/zyphra-textnorm \
    && cp LICENSE NOTICE /licenses/zonos3-mini/ && cp -r third_party/licenses /licenses/zonos3-mini/third_party \
    && cp servers/ggml/ggml/LICENSE /licenses/ggml/ \
    && cp third_party/zyphra-textnorm/LICENSE third_party/zyphra-textnorm/NOTICE /licenses/zyphra-textnorm/ \
    && cp -r third_party/zyphra-textnorm/licenses /licenses/zyphra-textnorm/third_party

# Ultra-slim PyTorch-less Ubuntu 24.04 runtime image: the zonos3-batch binary, CUDA libraries and models only
FROM ubuntu:24.04 AS runtime

ARG ZAC_VARIANT=full

LABEL org.opencontainers.image.source="https://github.com/HectorRguez/zonos3-batch" \
      org.opencontainers.image.description="Offline, high-throughput ZONOS3-Mini text-to-speech with one narrator voice (C++/ggml-cuda, no PyTorch)" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/usr/local/lib/cuda \
    ZONOS3_MODEL=/models/gguf/backbone-f16.gguf \
    ZONOS3_ZAC=/models/gguf/zac-${ZAC_VARIANT}.gguf \
    ZONOS3_STEER=/models/gguf/steer.gguf \
    ZONOS3_VOICES=/models/gguf/voices

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 10001 worker

COPY --from=builder /cuda-libs/ /usr/local/lib/cuda/
RUN echo "/usr/local/lib/cuda" > /etc/ld.so.conf.d/cuda.conf && ldconfig

# COPY --chown avoids duplicating the ~970 MB model layer in a separate RUN chown
COPY --chown=worker:worker --from=builder /models/gguf /models/gguf
COPY voices.json /models/gguf/voices/voices.json
COPY --from=builder /src/zonos3/servers/ggml/build/zonos3-batch /usr/local/bin/zonos3-batch
COPY --from=builder /licenses/ /usr/share/licenses/zonos3-batch/

USER worker
WORKDIR /work

ENTRYPOINT ["zonos3-batch"]
