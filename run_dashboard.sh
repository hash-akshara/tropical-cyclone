#!/usr/bin/env bash
# Launch script for Operational Cyclone Warning Dashboard
cd "$(dirname "$0")"
export HOME="$(pwd)"
./venv-torch/bin/streamlit run app.py "$@"
