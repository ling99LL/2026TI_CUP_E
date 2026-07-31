#!/usr/bin/env bash
set -u

PUZZLE_URL="http://127.0.0.1:8080"

for _attempt in $(seq 1 30); do
    if curl --silent --fail --max-time 1 "${PUZZLE_URL}/api/v1/status" >/dev/null 2>&1; then
        break
    fi
    sleep 0.25
done

if command -v chromium-browser >/dev/null 2>&1; then
    exec chromium-browser --app="${PUZZLE_URL}" --start-maximized
fi

if command -v chromium >/dev/null 2>&1; then
    exec chromium --app="${PUZZLE_URL}" --start-maximized
fi

if command -v firefox >/dev/null 2>&1; then
    exec firefox --new-window "${PUZZLE_URL}"
fi

exec xdg-open "${PUZZLE_URL}"

