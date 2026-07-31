#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="/home/jetson/jetson_puzzle"

if [[ "${EUID}" -ne 0 ]]; then
    echo "Run this installer as root."
    exit 1
fi

if [[ "${PROJECT_DIR}" != "${TARGET_DIR}" ]]; then
    install -d -o jetson -g jetson "${TARGET_DIR}"
    cp -a "${PROJECT_DIR}/." "${TARGET_DIR}/"
    PROJECT_DIR="${TARGET_DIR}"
fi

apt-get install -y --no-install-recommends \
    python3-flask \
    python3-yaml \
    python3-serial \
    python3-numpy \
    curl

install -d -o jetson -g jetson "${TARGET_DIR}/data/calibration"
install -d -o jetson -g jetson "${TARGET_DIR}/data/runs"
install -d /etc/jetson-puzzle

if [[ ! -f /etc/jetson-puzzle/config.yaml ]]; then
    install -m 0644 "${PROJECT_DIR}/config.yaml" /etc/jetson-puzzle/config.yaml
fi

install -m 0644 \
    "${PROJECT_DIR}/deploy/jetson-puzzle.service" \
    /etc/systemd/system/jetson-puzzle.service
chmod 0755 \
    "${TARGET_DIR}/scripts/launch_ui.sh" \
    "${TARGET_DIR}/scripts/diagnose.py" \
    "${TARGET_DIR}/scripts/install.sh"

install -d -o jetson -g jetson /home/jetson/Desktop
install -m 0755 \
    "${PROJECT_DIR}/deploy/jetson-puzzle.desktop" \
    "/home/jetson/Desktop/拼图装置.desktop"
chown jetson:jetson "/home/jetson/Desktop/拼图装置.desktop"
chown -R jetson:jetson "${TARGET_DIR}"
if command -v gio >/dev/null 2>&1; then
    runuser -u jetson -- \
        env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus \
        gio set "/home/jetson/Desktop/拼图装置.desktop" \
        metadata::trusted true >/dev/null 2>&1 || true
fi

systemctl daemon-reload
systemctl enable --now jetson-puzzle.service

echo "Jetson Puzzle is available at http://127.0.0.1:8080"
