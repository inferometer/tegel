#!/usr/bin/env bash
# container.sh - host-side helper for the Tegel dev container (image build + docker run + exec).
#
# Canonical image/container names:
#   image:     tegel-devcontainer:ubuntu-24.04
#   container: tegel-devcontainer
#   workspace: /workspaces/tegel (the repo checkout mounted from the host)
#   CUDA:      /opt/cuda-12.9 and /opt/cuda-13.0 (read-only host bind mounts)
#
# Usage:
#   tools/oldgpu/container.sh build-image
#   tools/oldgpu/container.sh up
#   tools/oldgpu/container.sh exec <command> [args...]
#   tools/oldgpu/container.sh build legacy|modern [build-dir]
#   tools/oldgpu/container.sh verify
#   tools/oldgpu/container.sh status
#   tools/oldgpu/container.sh down
#
# Environment overrides: TEGEL_DEV_IMAGE, TEGEL_DEV_CONTAINER, CUDA_12_9_ROOT, CUDA_13_0_ROOT.
# This helper only manages the container named above; it never touches other containers.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
image="${TEGEL_DEV_IMAGE:-tegel-devcontainer:ubuntu-24.04}"
name="${TEGEL_DEV_CONTAINER:-tegel-devcontainer}"
cuda12="${CUDA_12_9_ROOT:-/home/shogo/opt/cuda-12.9}"
cuda13="${CUDA_13_0_ROOT:-/home/shogo/opt/cuda-13.0}"

usage() {
  sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
}

ensure_image() {
  if ! docker image inspect "$image" >/dev/null 2>&1; then
    echo "container.sh: image $image not found; building it"
    docker build -t "$image" -f "$repo_root/.devcontainer/Dockerfile" "$repo_root/.devcontainer"
  fi
}

up() {
  ensure_image
  if ! docker container inspect "$name" >/dev/null 2>&1; then
    [ -d "$cuda12" ] || { echo "container.sh: CUDA 12.9 toolkit not found at $cuda12" >&2; exit 1; }
    [ -d "$cuda13" ] || { echo "container.sh: CUDA 13.0 toolkit not found at $cuda13" >&2; exit 1; }
    docker run -d \
      --name "$name" \
      --hostname tegel-devcontainer \
      --user vscode \
      -v "$repo_root:/workspaces/tegel" \
      -v "$cuda12:/opt/cuda-12.9:ro" \
      -v "$cuda13:/opt/cuda-13.0:ro" \
      -w /workspaces/tegel \
      "$image" sleep infinity >/dev/null
  else
    mounted="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/workspaces/tegel"}}{{.Source}}{{end}}{{end}}' "$name")"
    if [ "$mounted" != "$repo_root" ]; then
      echo "container.sh: existing container $name mounts $mounted at /workspaces/tegel, not $repo_root;" >&2
      echo "run '$0 down' first, or set TEGEL_DEV_CONTAINER=tegel-devcontainer-<name> for parallel worktrees" >&2
      exit 1
    fi
    if [ "$(docker inspect -f '{{.State.Running}}' "$name")" != "true" ]; then
      docker start "$name" >/dev/null
    fi
  fi
  if ! docker exec -u vscode "$name" test -x /opt/tegel/toolkits/cuda-12.9-clean/bin/nvcc; then
    docker exec -u vscode -w /workspaces/tegel "$name" \
      bash -lc 'bash tools/oldgpu/setup-cuda-overlays.sh'
  fi
}

case "${1:-help}" in
  build-image)
    docker build -t "$image" -f "$repo_root/.devcontainer/Dockerfile" "$repo_root/.devcontainer"
    ;;
  up)
    up
    echo "container.sh: $name is up ($image)"
    ;;
  exec)
    shift
    [ "$#" -gt 0 ] || { echo "container.sh: exec needs a command" >&2; exit 2; }
    up
    docker exec -u vscode -w /workspaces/tegel "$name" "$@"
    ;;
  build)
    shift
    [ "$#" -ge 1 ] || { echo "usage: $0 build <legacy|modern> [build-dir]" >&2; exit 2; }
    up
    docker exec -u vscode -w /workspaces/tegel "$name" \
      bash tools/oldgpu/build-profile.sh "$@"
    ;;
  verify)
    up
    docker exec -u vscode -w /workspaces/tegel "$name" \
      bash tools/oldgpu/verify-in-container.sh
    ;;
  status)
    docker ps -a --filter "name=^/${name}$"
    ;;
  down)
    docker rm -f "$name" >/dev/null 2>&1 || true
    ;;
  help|-h|--help)
    usage
    ;;
  *)
    echo "container.sh: unknown command '$1'" >&2
    usage >&2
    exit 2
    ;;
esac
