# TODO before submitting: pin by digest, e.g. python:3.12-slim-bookworm@sha256:<digest>
#   (get it with: docker buildx imagetools inspect python:3.12-slim-bookworm)
FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt requirements-dev.txt ./
RUN pip install -r requirements-dev.txt
COPY pytest.ini ./
COPY src ./src
COPY tests ./tests
COPY data ./data
# Default: run full test-suite, then demo + benchmark on data/sample_bonds.csv
CMD ["sh", "-c", "python -m pytest -q && python -m src.demo"]
