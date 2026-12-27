#!/bin/sh
# Copyright (C) 2026 Execute Software
# Keep the reviewed starter outside project inputs and application packages.
set -eu
rev=54c51426e142d6ed16c78431bb234ad0d2e1320d
root=$(CDPATH= cd -P -- "$(dirname -- "$0")/.." && pwd)
kit=${DJINN_KIT:-${XDG_CACHE_HOME:-"$HOME/.cache"}/execute/djinn/$rev}
case "$kit" in /*) ;; *) echo 'Use an absolute path for DJINN_KIT.' >&2; exit 2 ;; esac
if [ "$#" -ne 1 ]; then
    echo "Usage: sh scripts/djinn.sh setup|inspect|check|package|build|test|prepare" >&2
    exit 2
fi
case "$1" in
    setup)
        if [ ! -e "$kit" ]; then
            if [ -n "${DJINN_KIT:-}" ]; then
                echo 'DJINN_KIT must point to an existing checkout.' >&2
                exit 1
            fi
            umask 077
            mkdir -p "$(dirname "$kit")"
            stage=$(mktemp -d "$kit.tmp.XXXXXXXX")
            trap 'rm -rf -- "$stage"' EXIT
            git -C "$stage" init -q
            git -C "$stage" fetch --quiet --depth=1 --no-tags https://github.com/exec-software/exec.git "$rev"
            git -C "$stage" checkout -q --detach "$rev"
            mv -T -- "$stage" "$kit"
            trap - EXIT
        fi ;;
    inspect|check|package|build|test|prepare) ;;
    *) echo 'Unknown Djinn action.' >&2; exit 2 ;;
esac
if [ ! -x "$kit/.execute/djinn.an" ] ||
   [ "$(git -C "$kit" rev-parse --verify HEAD)" != "$rev" ] ||
   ! git -C "$kit" diff --quiet HEAD -- .execute ||
   ! extra=$(git -C "$kit" ls-files --others -- .execute) ||
   [ -n "$extra" ]; then
    echo 'A clean pinned Execute kit is required. Run sh scripts/djinn.sh setup or set DJINN_KIT.' >&2
    exit 1
fi
if [ "$1" = setup ]; then
    printf 'Verified Execute %s\n' "$rev"
    exit 0
fi
export PYTHONDONTWRITEBYTECODE=1
exec "$kit/.execute/djinn.an" "$1" --project "$root"
