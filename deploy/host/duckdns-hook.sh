#!/bin/bash

set -euo pipefail

DOMAIN="drishti-ai-image-detector"
TOKEN_FILE="/etc/drishti/duckdns.token"
API="https://www.duckdns.org/update"

update_dns() {
    response=$(curl -fsS --max-time 30 --get \
        --data-urlencode "domains=$DOMAIN" \
        --data-urlencode "token@$TOKEN_FILE" \
        "$@" "$API")

    if [ "$response" != "OK" ]; then
        echo "DuckDNS update failed" >&2
        exit 1
    fi
}

case "${1:-}" in
    auth)
        update_dns --data-urlencode "txt=$CERTBOT_VALIDATION"

        echo "DNS challenge record created."

        sleep 30

        for attempt in $(seq 1 15); do
            if dig +short +time=3 +tries=1 \
                @1.1.1.1 TXT "_acme-challenge.$CERTBOT_DOMAIN" \
                | grep -Fxq "\"$CERTBOT_VALIDATION\""; then

                echo "DNS challenge record verified."
                exit 0
            fi

            sleep 10
        done

        echo "DNS propagation verification timed out." >&2
        exit 1
        ;;

    cleanup)
        update_dns \
            --data-urlencode "txt=" \
            --data-urlencode "clear=true"

        echo "DNS challenge record removed."
        ;;

    *)
        echo "Invalid hook operation." >&2
        exit 1
        ;;
esac
