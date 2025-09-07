#!/bin/bash

# Enable faster builds with Bake
export COMPOSE_BAKE=true

# Create network if it doesn't exist
docker network inspect elx-bot-ai >/dev/null 2>&1 || \
  echo "Creating network elx-bot-ai..."
  docker network create elx-bot-ai

# Choose the appropriate configuration based on GPU availability
if command -v nvidia-smi &> /dev/null && nvidia-smi &> /dev/null; then
  echo "Starting with GPU configuration..."
  docker compose -f docker-compose.gpu.yml down
  docker compose -f docker-compose.gpu.yml up --build --remove-orphans -d
else
  echo "Starting with CPU configuration..."
  docker compose -f docker-compose.cpu.yml down
  docker compose -f docker-compose.cpu.yml up --build --remove-orphans -d
fi