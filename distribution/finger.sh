#!/bin/sh
set -eu
base=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ "$#" -lt 2 ]; then echo 'Usage: finger.sh INPUT OUTPUT [CLI options]' >&2; exit 2; fi
for arg in "$@"; do
    if [ "$arg" = "--history-model" ]; then echo 'Use bcno-apf directly to select another model' >&2; exit 2; fi
done
if [ ! -x "$base/bcno-apf" ] || [ ! -f "$base/models/event.packed" ]; then echo 'Missing executable or bundled model' >&2; exit 2; fi
exec "$base/bcno-apf" "$@" --history-model "$base/models/event.packed"
