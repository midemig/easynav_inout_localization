#!/usr/bin/env bash
# Applies this repository's changes to easynav_plugins (AMCL: quality, hints, reset, fit queries,
# first odometry; FusionLocalizer: global_filter.plugin) on the commit pinned in dependencies.repos.
# usage: scripts/apply_patches.sh [path to src/easynav_plugins]   (idempotent)
set -e
HERE=$(cd "$(dirname "$0")/.." && pwd)
PLUGINS=${1:-$HERE/../easynav_plugins}
PATCH=$HERE/patches/easynav_plugins_arbiter.patch
if git -C "$PLUGINS" apply --reverse --check "$PATCH" 2>/dev/null; then
  echo "easynav_plugins: patch already applied"
else
  git -C "$PLUGINS" apply "$PATCH"
  echo "easynav_plugins: patch applied"
fi
