#!/bin/bash
open -a Docker
while ! docker info > /dev/null 2>&1; do
  echo "Waiting for Docker daemon to start..."
  sleep 5
done
docker-compose up -d
