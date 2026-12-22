#!/usr/bin/env bash
set -euo pipefail

sudo apt-get update
sudo apt-get install -y python3.11 python3.11-venv python3-opencv i2c-tools libatlas-base-dev

python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[pi,dev]"

echo "Setup complete. Enable I2C and UART via raspi-config if not already enabled."
