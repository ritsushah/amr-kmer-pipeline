# syntax=docker/dockerfile:1
# Multi-stage image: Bioconda KMC binaries + slim Python 3.11 runtime.
# KMC from conda-forge is linked against a newer libstdc++ than Debian
# Bookworm ships (GLIBCXX_3.4.32). Copy the conda C++ runtime next to the
# binaries; ldd must run against the *conda* copies so RPATH resolves.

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
    && for soname in libstdc++.so libgcc_s.so libgomp.so libz.so; do \
         cp -a /opt/conda/lib/${soname}* /opt/kmc/lib/ 2>/dev/null || true; \
       done \
    && for binary in /opt/conda/bin/kmc /opt/conda/bin/kmc_tools /opt/conda/bin/kmc_dump; do \
         if [ -x "${binary}" ]; then \
           ldd "${binary}" \
             | awk '/\/opt\/conda\// {print $3}' \
             | while read -r lib; do \
                 if [ -n "${lib}" ] && [ -f "${lib}" ]; then cp -a "${lib}" /opt/kmc/lib/; fi; \
               done; \
         fi; \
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

RUN output="$(/opt/kmc/bin/kmc 2>&1 || true)" \
    && printf '%s\n' "${output}" \
    && if printf '%s\n' "${output}" | grep -q 'GLIBCXX'; then \
         echo "KMC libstdc++ ABI mismatch; conda runtime libs were not copied" >&2; \
         ls -l /opt/kmc/lib >&2; \
         ldd /opt/kmc/bin/kmc >&2 || true; \
         exit 1; \
       fi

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
