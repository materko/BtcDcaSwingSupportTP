# Freqtrade + the dev tooling needed to run the test suite inside the
# container. The official image already runs as the unprivileged `ftuser`
# and puts ~/.local/bin on PATH, so a --user install is enough.
FROM freqtradeorg/freqtrade:stable

COPY --chown=ftuser:ftuser requirements-dev.txt /tmp/requirements-dev.txt

RUN pip install --no-cache-dir --user -r /tmp/requirements-dev.txt \
    && rm /tmp/requirements-dev.txt

WORKDIR /freqtrade
