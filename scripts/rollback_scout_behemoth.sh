#!/usr/bin/env bash
set -euo pipefail
exec python3 "$(dirname -- "$0")/scout_deployment.py" rollback "$@"
