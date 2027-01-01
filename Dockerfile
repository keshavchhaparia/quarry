# Single image, two roles. `query-api` and `ingest-worker` run the SAME image with
# different start commands — they must never diverge, because an index built by the
# worker is only readable by an API running identical chunker/embedder code.
FROM python:3.11-slim

# libgomp: OpenMP runtime torch needs. curl: container healthcheck.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Cap the thread pool at the IMAGE level too, not only in code.
#
# torch sizes its pool from the HOST's core count, which inside a container is a lie.
# Measured on Railway (host reported 48 cores): the default spawned 48 threads into a
# small cgroup and a single embed took 1,796 ms. Capped to 8 it took 31 ms — 58x, and
# the entire difference between failing a 100 ms latency budget by 20x and passing it.
# quarry/adapters/embedders/sentence_transformer.py also sets this from the cgroup quota;
# belt and braces, because getting it wrong is silent and catastrophic.
ENV OMP_NUM_THREADS=8 \
    MKL_NUM_THREADS=8 \
    TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

# The CPU build of torch first. The default one brings gigabytes of CUDA libraries, which a host without
# a GPU never uses. For a GPU host, build with --build-arg TORCH_INDEX=https://pypi.org/simple
ARG TORCH_INDEX="https://download.pytorch.org/whl/cpu"
RUN pip install --no-cache-dir torch torchvision --index-url ${TORCH_INDEX}

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Bake in the default embedder, the one for other languages, and the previous default that older indexes
# use. Without this, the first query after every deploy pays a 4-8 second model download — measured, and
# it lands on a real caller.
ARG PRELOAD_EMBEDDERS="ibm-granite/granite-embedding-small-english-r2 ibm-granite/granite-embedding-97m-multilingual-r2 thenlper/gte-base"
RUN python -c "from sentence_transformers import SentenceTransformer as S; [S(m) for m in '${PRELOAD_EMBEDDERS}'.split()]"

# The models that read and chunk PDFs, for the same reason: the first PDF after a deploy took 98 s, almost
# all of it this download. Docling's defaults load what Quarry uses: layout, tables, OCR and the tokenizer.
RUN python -c "from docling.chunking import HybridChunker; from docling.datamodel.base_models import InputFormat; \
from docling.document_converter import DocumentConverter; \
HybridChunker(); DocumentConverter().initialize_pipeline(InputFormat.PDF)"

COPY quarry ./quarry
COPY migrations ./migrations
COPY scripts/start.sh ./scripts/start.sh

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD curl -fsS http://localhost:8080/health || exit 1

# Role is chosen by QUARRY_ROLE inside start.sh, NOT by a per-service start command.
# See scripts/start.sh for why.
CMD ["sh", "scripts/start.sh"]
