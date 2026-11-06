#!/usr/bin/env bash
# Record the environment that produced a result.
# Usage: capture_env.sh [output-file]   (default: stdout)
#
# Exits non-zero if the record could not be written. A reproducibility record
# that silently fails to save is worse than none.
set -uo pipefail

out="${1:-}"

# Resolve one interpreter and use it for everything below. Asking PATH
# separately for `python` and `pip` can record a version and a package list
# from two different environments.
if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
    python_bin="$VIRTUAL_ENV/bin/python"
elif [ -n "${CONDA_PREFIX:-}" ] && [ -x "$CONDA_PREFIX/bin/python" ]; then
    python_bin="$CONDA_PREFIX/bin/python"
else
    python_bin="$(command -v python || command -v python3 || true)"
fi

report() {
    echo "captured:  $(date +%Y-%m-%dT%H:%M:%S%z)"
    echo "host:      $(hostname)"
    echo "user:      ${USER:-unknown}"
    echo "cwd:       $(pwd)"
    echo

    echo "## git"
    if git rev-parse --git-dir >/dev/null 2>&1; then
        echo "commit:    $(git rev-parse HEAD)"
        echo "branch:    $(git rev-parse --abbrev-ref HEAD)"
        if [ -n "$(git status --porcelain)" ]; then
            echo "tree:      DIRTY - uncommitted changes; this run is not reproducible from the commit alone"
            git status --short | sed 's/^/           /'
        else
            echo "tree:      clean"
        fi
    else
        echo "           not a git repository"
    fi
    echo

    echo "## python"
    if [ -n "$python_bin" ]; then
        echo "which:     $python_bin"
        echo "version:   $("$python_bin" --version 2>&1)"
    else
        echo "           no python on PATH"
    fi
    [ -n "${CONDA_DEFAULT_ENV:-}" ] && echo "conda env: $CONDA_DEFAULT_ENV"
    [ -n "${VIRTUAL_ENV:-}" ] && echo "venv:      $VIRTUAL_ENV"
    echo

    echo "## packages"
    if [ -n "$python_bin" ]; then
        # -m pip guarantees the packages belong to the interpreter above.
        "$python_bin" -m pip list --format=freeze 2>&1 || echo "           pip unavailable"
    else
        echo "           no interpreter to query"
    fi
    echo

    echo "## gpu"
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=name,driver_version,memory.total \
                   --format=csv,noheader 2>&1 || echo "           nvidia-smi failed"
    else
        echo "           no nvidia-smi; CPU run or no GPU visible"
    fi
}

# 2>&1 inside the redirect keeps tool warnings in the record rather than
# letting them escape to the terminal, where they are lost.
if [ -z "$out" ]; then
    report 2>&1
    exit 0
fi

mkdir -p "$(dirname "$out")" 2>/dev/null
if ! report > "$out" 2>&1; then
    echo "capture_env.sh: could not write $out" >&2
    exit 1
fi
echo "environment recorded to $out"
exit 0
