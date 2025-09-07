#!/bin/sh

# Check if the necessary environment variables are set, if needed
if [ -z "$HOST" ]; then
  export HOST="0.0.0.0"
fi

if [ -z "$PORT" ]; then
  export PORT=8000
fi

# Start FastAPI application with Uvicorn
exec uvicorn main:app --host $HOST --port $PORT --reload --workers=4