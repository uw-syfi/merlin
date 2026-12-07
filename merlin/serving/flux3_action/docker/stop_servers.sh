#!/bin/bash
docker ps -a --format '{{.Names}}' | grep '^flux3-server-' | xargs -r docker rm -f > /dev/null
