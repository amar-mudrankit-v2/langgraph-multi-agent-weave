# Dockerfile for Supervisor Agent
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Set environment variables
ENV PYTHONPATH=/app/supervisor-agent
ENV PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy project files. # Build context is agents/ (see scripts/build.sh), so the shared package
# in agents/common can be installed too.
COPY common/ ./common/
COPY supervisor-agent/pyproject.toml supervisor-agent/README.md ./supervisor-agent/
COPY supervisor-agent/src/ ./supervisor-agent/src/

# Install the shared package and the agent together
RUN pip install --no-cache-dir -e ./common -e ./supervisor-agent

# Create non-root user
RUN useradd --create-home --shell /bin/bash supervisor
RUN chown -R supervisor:supervisor /app
USER supervisor

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the supervisor agent service
WORKDIR /app/supervisor-agent/src
CMD ["python", "main.py"]
