FROM python:3.11-slim

# Copiar los ejecutables de uv desde la imagen oficial
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Evitar archivos .pyc, forzar logs inmediatos y configurar PYTHONPATH
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app
# Agregar el entorno virtual que creará uv directamente al PATH
ENV PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Instalar dependencias del sistema mínimas si alguna librería requiere compilación
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt-get/lists/*

# Copiar únicamente los archivos de definición de dependencias para aprovechar la caché de Docker
COPY pyproject.toml uv.lock ./

# Instalar todas las dependencias en el entorno virtual de la imagen
RUN uv sync --frozen --no-install-project --no-dev

# Crear las carpetas de datos
RUN mkdir -p data/input data/output

# Copiar el código fuente del proyecto
COPY embed /app/embed
COPY src /app/src

# Sincronizar el proyecto e instalarlo completamente
RUN uv sync --frozen --no-dev

RUN uv run python embed/download.py

# Ejecutar el pipeline de ingesta usando uv
RUN uv run python src/ingest.py

EXPOSE 8501

# Comando por defecto para correr la app
CMD ["sh", "-c", "uv run python src/db_prep.py && uv run streamlit run src/app.py --server.port=8501 --server.address=0.0.0.0"]