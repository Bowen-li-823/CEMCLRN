# Cloud tier container (API + dashboard + phone app). Build from the REPO ROOT:
#   docker build -f cloud/Dockerfile -t wastewise-cloud .
#   docker run -p 8000:8000 -e ADMIN_TOKEN=secret -v $PWD/data:/data wastewise-cloud
# Add --build-arg WITH_TF=1 to also enable server-side inference (needs ~2 GB RAM).
FROM python:3.11-slim
ARG WITH_TF=0
WORKDIR /srv
COPY cloud/requirements.txt cloud/requirements-ml.txt cloud/
RUN pip install --no-cache-dir -r cloud/requirements.txt && \
    if [ "$WITH_TF" = "1" ]; then pip install --no-cache-dir tensorflow-cpu scikit-learn matplotlib; fi
COPY shared/ shared/
COPY mobile/ mobile/
COPY cloud/ cloud/
ENV DATA_DIR=/data
WORKDIR /srv/cloud
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
