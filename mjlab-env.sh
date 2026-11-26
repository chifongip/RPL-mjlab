#!/usr/bin/env bash
set -euo pipefail

port_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mjlab_dir="$port_dir/../mjlab"

usage() {
    cat <<'EOF'
Usage:
  mjlab-env.sh sync {cu130|cu126|cpu} [uv sync options]
  mjlab-env.sh install [uv pip install options]
  mjlab-env.sh run <venv-command> [args...]

The sibling mjlab checkout supplies the project and lockfile. The virtual
environment lives in RPL-mjlab/.venv. Set UV_CACHE_DIR to reuse another cache.
EOF
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    sync|install|run) action=$1; shift ;;
    *) usage >&2; exit 2 ;;
esac

if [[ ! -f "$mjlab_dir/pyproject.toml" || ! -f "$mjlab_dir/uv.lock" ]]; then
    printf 'The local MJLab project and uv.lock are required at %s\n' "$mjlab_dir" >&2
    exit 1
fi

export UV_PROJECT_ENVIRONMENT="$port_dir/.venv"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$port_dir/.uv-cache}"
export RPL_SOURCE_ROOT="${RPL_SOURCE_ROOT:-$port_dir/../RPL}"
cd -- "$port_dir"

if [[ "$action" == sync ]]; then
    case "${1:-}" in
        cu130|cu126|cpu) profile=$1; shift ;;
        *) usage >&2; exit 2 ;;
    esac
    exec uv sync --project "$mjlab_dir" --locked --no-dev --inexact --extra "$profile" "$@"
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
holosoma_src="$RPL_SOURCE_ROOT/thirdparty/holosoma/src/holosoma"
export PYTHONPATH="$holosoma_src${PYTHONPATH:+:$PYTHONPATH}"
exec uv run --project "$mjlab_dir" --no-sync -- "$venv_command" "$@"
