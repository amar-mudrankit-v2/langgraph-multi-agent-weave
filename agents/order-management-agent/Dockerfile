FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy project files. The build context is agents/ (see scripts/build.sh),
# so the shared package in agents/common can be installed too.
COPY common/ ./common/
COPY order-management-agent/pyproject.toml order-management-agent/README.md ./order-management-agent/
COPY order-management-agent/src/ ./order-management-agent/src/

# Install the shared package and the agent together
RUN pip install --no-cache-dir -e ./common -e ./order-management-agent

# Create non-root user
RUN useradd --create-home --shell /bin/bash supervisor
RUN chown -R supervisor:supervisor /app

# Switch to non-root user
USER supervisor

# Set environment variables
ENV PYTHONPATH=/app/order-management-agent
ENV AGENT_PORT=8001

# Expose port
EXPOSE 8001

# Set working directory to src
WORKDIR /app/order-management-agent/src

# Start the agent
CMD ["python", "main.py"]
