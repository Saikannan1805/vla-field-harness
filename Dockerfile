# Harness only: no torch, no CUDA, around 200 MB. Enough to run the bundled
# policies, the full test suite and the report generator.
#
# For real checkpoints, start from a CUDA base and add the models extra:
#   FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime
#   RUN pip install -e '.[models]'
FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e .

COPY tests ./tests

ENTRYPOINT ["vla-harness"]
CMD ["--help"]
