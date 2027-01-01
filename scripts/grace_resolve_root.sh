#!/bin/bash
# Resolve the results root from a config; fail if an explicit root disagrees.
set -euo pipefail

CONFIG="${1:?usage: grace_resolve_root.sh CONFIG [REQUESTED_ROOT]}"
REQUESTED="${2:-}"
if [ ! -f "$CONFIG" ]; then
    echo "ERROR: config not found: $CONFIG" >&2
    exit 1
fi

CFG_ROOT=$(sed -n 's/^results_dir:[[:space:]]*//p' "$CONFIG" | head -n 1 | tr -d "\"'\r" | sed 's/[[:space:]]*$//')
if [ -z "$CFG_ROOT" ]; then
    echo "ERROR: no top-level results_dir in $CONFIG" >&2
    exit 1
fi
if [ -n "$REQUESTED" ] && [ "$REQUESTED" != "$CFG_ROOT" ]; then
    echo "ERROR: RESULTS_ROOT=$REQUESTED does not match $CONFIG results_dir=$CFG_ROOT" >&2
    exit 2
fi
printf '%s\n' "$CFG_ROOT"
