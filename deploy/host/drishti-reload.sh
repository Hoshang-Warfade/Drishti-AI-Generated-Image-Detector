#!/bin/bash

set -euo pipefail

if [ "${RENEWED_LINEAGE:-}" != "/etc/letsencrypt/live/drishti-ai-image-detector.duckdns.org" ]; then
    exit 0
fi

/usr/bin/docker exec drishti-frontend-1 nginx -t
/usr/bin/docker exec drishti-frontend-1 nginx -s reload
