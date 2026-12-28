# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM python:3.14-slim-bookworm

ARG VIBE_VERSION

RUN test -n "$VIBE_VERSION" \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        bash \
        ca-certificates \
        curl \
        file \
        gh \
        git \
        git-lfs \
        jq \
        tar \
        unzip \
        wget \
    && pip install --no-cache-dir "mistral-vibe==${VIBE_VERSION}" \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

ENTRYPOINT ["vibe"]
