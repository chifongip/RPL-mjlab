#!/usr/bin/env bash
set -euo pipefail

port_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

usage() {
    cat <<'EOF'
Usage:
  mjlab-env.sh sync {cu130|cu126|cpu} [uv sync options]
  mjlab-env.sh install [uv pip install options]
  mjlab-env.sh run <venv-command> [args...]

Sync installs RPL-mjlab and its pinned training dependencies into .venv.
Install refreshes the editable package without changing its dependencies.
Set UV_CACHE_DIR to reuse another cache.
EOF
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    sync|install|run) action=$1; shift ;;
    *) usage >&2; exit 2 ;;
esac

export UV_PROJECT_ENVIRONMENT="$port_dir/.venv"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$port_dir/.uv-cache}"
cd -- "$port_dir"

if [[ "$action" == sync ]]; then
    case "${1:-}" in
        cu130|cu126|cpu) profile=$1; shift ;;
        *) usage >&2; exit 2 ;;
    esac
    exec uv sync --locked --no-dev --inexact --python '>=3.11,<3.15' --extra "$profile" "$@"
fi

if [[ "$action" == install ]]; then
    exec uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --no-deps --editable "$port_dir" "$@"
fi

if [[ $# -eq 0 ]]; then
    usage >&2
    exit 2
fi
venv_command="$UV_PROJECT_ENVIRONMENT/bin/$1"
shift
if [[ ! -x "$venv_command" ]]; then
    printf 'Command is missing from the MJLab environment at %s. Run mjlab-env.sh sync first.\n' \
        "$venv_command" >&2
    exit 1
fi
exec "$venv_command" "$@"
