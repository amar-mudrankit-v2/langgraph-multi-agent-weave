# Multi-stage build for Product Recommendation Agent
FROM python:3.11-slim as builder

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
# Build context is agents/ (see scripts/build.sh), so the shared package
# in agents/common can be installed too.
COPY common/ ./common/
COPY product-recommendation-agent/pyproject.toml ./
# Copy readme.md
COPY product-recommendation-agent/README.md ./

# Install dependencies
RUN pip install --no-cache-dir ./common -e .

# Production stage
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application code
COPY product-recommendation-agent/src/ ./

# Create non-root user
RUN useradd --create-home --shell /bin/bash app
RUN chown -R app:app /app
USER app

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8002/health')"

# Expose port
EXPOSE 8002

# Run application
CMD ["python", "main.py"]