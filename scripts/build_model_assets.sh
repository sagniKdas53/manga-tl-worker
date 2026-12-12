#!/usr/bin/env bash
# Builds the three local models the worker pins (YOLO bubble, CTD text mask, AOT inpainter) from
# their public upstream sources into OUT_DIR, checks each against the SHA-256 pinned in
# src/worker/config.py, and writes OUT_DIR/SHA256SUMS. CI uses it (this repo's Model assets
# workflow, and manga-tl's browser release gate) so no copy from anyone's machine is needed.
#
#   yolo11n_bubble.onnx  Hugging Face juithealien/manga109-segmentation-bubble best.pt, exported
#                        with src/worker/utils/export_yolo.py's settings (ONNX, imgsz 1280, simplify)
#   ctd_seg_dyn.onnx     comic-text-detector ONNX from zyddnys/manga-image-translator beta-0.3,
#                        trimmed to the seg head with a dynamic input (corpus
#                        gaps/manga-tl-erasure-eval/scripts/extract.py)
#   lama_aot.onnx        frederik-uni/manga-image-translator-rust release lama_aot, as published
#
# The files are for CI and local use only. Do not publish them (release, artifact, image layer)
# until each model's license has been reviewed.
#
# AOT and CTD must match their pins exactly. The YOLO export is not byte-identical across
# ultralytics/torch versions, so a YOLO mismatch fails only without --allow-yolo-drift; with it,
# the mismatch is printed as a warning (the worker logs the same warning when it loads the file).
#
# Usage: scripts/build_model_assets.sh [--install] [--allow-yolo-drift] OUT_DIR
#   --install  install the export tools (CPU torch, ultralytics, onnx, ...) into the active
#              virtual environment first, with uv when it is on PATH (pip otherwise). Refused
#              outside a virtual environment: never into a system or user interpreter.
set -euo pipefail

install=false
allow_yolo_drift=false
out=""
for arg in "$@"; do
  case "$arg" in
    --install) install=true ;;
    --allow-yolo-drift) allow_yolo_drift=true ;;
    -*) echo "unknown option: $arg" >&2; exit 2 ;;
    *) out=$arg ;;
  esac
done
[ -n "$out" ] || { echo "usage: $0 [--install] [--allow-yolo-drift] OUT_DIR" >&2; exit 2; }

here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
config="$here/src/worker/config.py"
mkdir -p "$out"
out=$(cd "$out" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

if $install; then
  if [ -z "${VIRTUAL_ENV:-}" ]; then
    echo "--install needs an active virtual environment (uv venv DIR && . DIR/bin/activate)" >&2
    exit 2
  fi
  if command -v uv >/dev/null 2>&1; then
    pip_install=(uv pip install --python "$VIRTUAL_ENV/bin/python")
  else
    pip_install=("$VIRTUAL_ENV/bin/python" -m pip install)
  fi
  "${pip_install[@]}" --index-url https://download.pytorch.org/whl/cpu torch torchvision
  "${pip_install[@]}" ultralytics onnx onnxslim onnxruntime huggingface_hub
fi
python - <<'PY'
from importlib import metadata

for name in ("torch", "torchvision", "ultralytics", "onnx", "onnxslim", "onnxruntime", "huggingface_hub"):
    try:
        print(f"{name}=={metadata.version(name)}")
    except metadata.PackageNotFoundError:
        print(f"{name}: not installed")
PY

echo "== AOT inpainter"
curl -fsSL --retry 3 -o "$out/lama_aot.onnx" \
  https://github.com/frederik-uni/manga-image-translator-rust/releases/download/lama_aot/model.onnx

echo "== CTD text mask (seg head, dynamic input)"
curl -fsSL --retry 3 -o "$work/ctd.onnx" \
  https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt.onnx
python - "$work/ctd.onnx" "$work/ctd_seg.onnx" "$out/ctd_seg_dyn.onnx" <<'PY'
import sys

import onnx

src, seg, dst = sys.argv[1:]
onnx.utils.extract_model(src, seg, ["images"], ["seg"])
m = onnx.load(seg)
for t in (m.graph.input[0], m.graph.output[0]):
    d = t.type.tensor_type.shape.dim
    d[2].dim_param, d[3].dim_param = "h", "w"
onnx.save(m, dst)
PY

echo "== YOLO bubble"
python - "$work" "$out/yolo11n_bubble.onnx" <<'PY'
import shutil
import sys

from huggingface_hub import hf_hub_download
from ultralytics import YOLO

cache, dst = sys.argv[1:]
pt = hf_hub_download(repo_id="juithealien/manga109-segmentation-bubble", filename="best.pt", cache_dir=cache)
shutil.move(YOLO(pt).export(format="onnx", imgsz=1280, simplify=True), dst)
PY

echo "== Checking against the pins"
pin() { grep -oP "^$1_PINNED_CHECKSUM = \"\K[0-9a-f]{64}" "$config"; }
status=0
for pair in YOLO:yolo11n_bubble AOT:lama_aot CTD:ctd_seg_dyn; do
  key=${pair%%:*}; file=$out/${pair#*:}.onnx
  want=$(pin "$key"); got=$(sha256sum "$file" | cut -d' ' -f1)
  if [ "$want" = "$got" ]; then
    echo "OK       ${file##*/} $got"
  elif [ "$key" = YOLO ] && $allow_yolo_drift; then
    echo "::warning::${file##*/} differs from the pin (pinned $want, built $got); the export is not byte-reproducible across ultralytics/torch versions"
  else
    echo "::error::${file##*/} differs from the pin: pinned $want, built $got"
    status=1
  fi
done
(cd "$out" && sha256sum ./*.onnx | sed 's#  \./#  #' > SHA256SUMS && cat SHA256SUMS)
exit $status
