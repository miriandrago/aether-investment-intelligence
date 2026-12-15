FROM python:3.12-slim
WORKDIR /app
COPY aether.py test_aether.py ./
RUN python -m unittest -v
ENTRYPOINT ["python", "aether.py"]
