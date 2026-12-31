# BASE_IMAGE is injected by build-workspace-docker.yml (defaults to DEFAULT_BASE_IMAGE)
ARG BASE_IMAGE
ARG BASE_BUILD_IMAGE
ARG OUT_DIR=/tmp/ugbio
FROM $BASE_BUILD_IMAGE AS build

ARG OUT_DIR
ARG MODULE_DIR=featuremap
RUN mkdir -p $OUT_DIR

# Create virtual environment for pip install
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY ./src/ ./src/

#build dependened + module
RUN pip install build
RUN python -m build --outdir $OUT_DIR --wheel ./src/core
RUN python -m build --outdir $OUT_DIR --wheel ./src/ppmseq
RUN python -m build --outdir $OUT_DIR --wheel ./src/$MODULE_DIR

# Install wheels — C extensions compile here, not in runtime
RUN pip install ${OUT_DIR}/*.whl

# featuremap-rs: Rust per-shard FeatureMap VCF -> filtered Parquet (src/featuremap/featuremap-rs, used with
# `featuremap_to_dataframe --filtered-shards`). The toolchain and cmake (zlib-ng build of libz-sys, bundled htslib
# 1.25 via hts-sys) stay in this stage; only the binary goes into the venv that is copied to the runtime image.
# Built on this bookworm stage so it links against the runtime image's glibc.
ARG RUST_TOOLCHAIN=1.97.1
RUN apt-get update && apt-get install -y --no-install-recommends cmake && rm -rf /var/lib/apt/lists/*
RUN wget -qO /tmp/rustup-init.sh https://sh.rustup.rs \
    && sh /tmp/rustup-init.sh -y --no-modify-path --profile minimal --default-toolchain ${RUST_TOOLCHAIN} \
    && rm /tmp/rustup-init.sh
RUN $HOME/.cargo/bin/cargo build --release --locked \
        --manifest-path ./src/$MODULE_DIR/featuremap-rs/Cargo.toml --target-dir /tmp/featuremap-rs-target \
    && install -m 0755 /tmp/featuremap-rs-target/release/featuremap-rs /opt/venv/bin/featuremap-rs \
    && rm -rf /tmp/featuremap-rs-target $HOME/.cargo/registry \
    && /opt/venv/bin/featuremap-rs --version

##################################################################
FROM $BASE_IMAGE

RUN groupadd ugbio && useradd -m ugbio -g ugbio

# Copy pre-built virtual environment from build stage (no compilation in runtime)
COPY --from=build /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

USER ugbio

WORKDIR /home/ugbio
