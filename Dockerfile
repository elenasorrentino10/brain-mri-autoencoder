# One image for both training and inference, locally or on Amazon SageMaker.
#   docker run IMAGE train   -> reads /opt/ml/input/data/train/dataset.npz, writes /opt/ml/model
#   docker run IMAGE serve   -> HTTP server on port 8080 (/ping, /invocations)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    KERAS_BACKEND=tensorflow \
    TF_CPP_MIN_LOG_LEVEL=2 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /opt/program
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps . \
    && useradd --create-home --uid 1000 app \
    && mkdir -p /opt/ml/model /opt/ml/input/data/train /opt/ml/output \
    && chown -R app /opt/ml

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
USER app
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["serve"]
