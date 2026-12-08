#!/bin/bash

set -euo pipefail

DOMAIN="drishti-ai-image-detector"
TOKEN_FILE="/etc/drishti/duckdns.token"

IMDS_TOKEN=$(curl -fsS --noproxy '*' --max-time 10 \
    -X PUT "http://169.254.169.254/latest/api/token" \
    -H "X-aws-ec2-metadata-token-ttl-seconds: 60")

PUBLIC_IP=$(curl -fsS --noproxy '*' --max-time 10 \
    -H "X-aws-ec2-metadata-token: $IMDS_TOKEN" \
    http://169.254.169.254/latest/meta-data/public-ipv4)

response=$(curl -fsS --max-time 30 --get \
    --data-urlencode "domains=$DOMAIN" \
    --data-urlencode "token@$TOKEN_FILE" \
    --data-urlencode "ip=$PUBLIC_IP" \
    https://www.duckdns.org/update)

if [ "$response" != "OK" ]; then
    echo "DuckDNS update failed" >&2
    exit 1
fi

echo "DuckDNS update successful: $PUBLIC_IP"
