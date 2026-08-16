# syntax=docker/dockerfile:1
# Multi-stage image: Bioconda KMC binaries + slim Python 3.11 runtime.

FROM mambaorg/micromamba:1.5.10 AS kmc-builder

USER root
SHELL ["/bin/bash", "-lc"]

RUN apt-get update \
    && apt-get install -y --no-install-recommends libc-bin \
    && rm -rf /var/lib/apt/lists/* \
    && micromamba install -y -n base -c conda-forge -c bioconda "kmc>=3.2" \
    && micromamba clean --all --yes \
    && mkdir -p /opt/kmc/bin /opt/kmc/lib \
    && cp /opt/conda/bin/kmc /opt/kmc/bin/kmc \
    && cp /opt/conda/bin/kmc_tools /opt/kmc/bin/kmc_tools \
    && if [ -x /opt/conda/bin/kmc_dump ]; then cp /opt/conda/bin/kmc_dump /opt/kmc/bin/kmc_dump; fi \
    && for binary in /opt/kmc/bin/kmc*; do \
         ldd "${binary}" \
           | awk '/\/opt\/conda\// {print $3}' \
           | while read -r lib; do \
               if [ -n "${lib}" ] && [ -f "${lib}" ]; then cp -n "${lib}" /opt/kmc/lib/; fi; \
             done; \
       done


FROM python:3.11-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATH="/opt/kmc/bin:${PATH}" \
    LD_LIBRARY_PATH="/opt/kmc/lib"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgomp1 \
        libstdc++6 \
        zlib1g \
    && rm -rf /var/lib/apt/lists/*

COPY --from=kmc-builder /opt/kmc /opt/kmc

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY src /app/src
COPY scripts /app/scripts
COPY tests /app/tests
COPY pytest.ini /app/pytest.ini

RUN useradd --create-home --uid 1000 --shell /bin/bash amr \
    && mkdir -p /app/data/raw /app/data/processed /app/data/outputs \
    && chown -R amr:amr /app \
    && chmod +x /app/scripts/smoke_test.sh

USER amr

CMD ["bash", "scripts/smoke_test.sh"]
