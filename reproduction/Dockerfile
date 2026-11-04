FROM python:3.10.19-slim-bookworm@sha256:23f63358922e79a794f71be8f3723c84e5ccca9638af3f74456dc73d6184499e
COPY requirements-headline.txt /tmp/requirements-headline.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements-headline.txt
WORKDIR /study
ENV PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR=/tmp/numba-cache
