#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
target="${1:?Usage: restore_environment.sh NEW_ABSOLUTE_PREFIX [genarm|seat|base]}"
family="${2:-genarm}"
case "$family" in genarm|seat|base) ;; *) echo 'Unknown environment' >&2; exit 2;; esac
[[ "$target" = /* && ! -e "$target" ]] || { echo 'New absolute, nonexistent prefix required; nothing overwritten.' >&2; exit 2; }
command -v conda >/dev/null || { echo 'Install Miniforge/Conda first.' >&2; exit 2; }
export PYTHONNOUSERSITE=1
# The recorded torch wheels carry the +cu128 local version tag.
export PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu128
config="$(mktemp --suffix=.yml)"
trap 'rm -f -- "$config"' EXIT
python3 - "$root" "$family" "$config" <<'PY'
import sys
from pathlib import Path
root=Path(sys.argv[1]);folder=root/'backup_metadata/environment'/sys.argv[2]
src=folder/'environment-restoration.yml' if (folder/'environment-restoration.yml').exists() else folder/'environment.yml'
text=src.read_text().replace('/home/jupyter-iec2024se10/Test-time-Alignment',str(root))
text='\n'.join(line for line in text.splitlines() if not line.startswith('prefix:'))+'\n'
Path(sys.argv[3]).write_text(text)
PY
conda env create --prefix "$target" --file "$config"
"$target/bin/python" -m pip check
echo 'Environment restored. Research entrypoints select their own vendored PEFT via sys.path.'
echo 'Review backup_metadata/environment/modified-packages.json before applying any local package patches.'
