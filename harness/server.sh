#!/bin/bash
# Runs the harness on the fyTruck server with the API key the app already uses (read from /etc/wasooli.env, never printed).
set -e
cd "$(dirname "$0")/.."
line=$(sudo grep -E '^(export )?ANTHROPIC_API_KEY=' /etc/wasooli.env | tail -1 || true)
line=${line#export }
ANTHROPIC_API_KEY=$(printf '%s' "${line#ANTHROPIC_API_KEY=}" | tr -d "\"'")
export ANTHROPIC_API_KEY
line=$(sudo grep -E '^(export )?MAPBOX_TOKEN=' /etc/wasooli.env | tail -1 || true)
line=${line#export }
MAPBOX_TOKEN=$(printf '%s' "${line#MAPBOX_TOKEN=}" | tr -d "\"'")
export MAPBOX_TOKEN
exec python3 harness/run.py --plan "$1" --budget "${2:-30}"
