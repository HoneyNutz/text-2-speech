#!/bin/bash
# Startup script for Azure Web App for Containers

# Start Streamlit application on port 80 (required by Azure App Service by default)
echo "Starting Streamlit application..."
uv run streamlit run app.py --server.port 80 --server.address 0.0.0.0
