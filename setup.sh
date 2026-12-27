#!/bin/sh
# Creates .venv and downloads the pretrained weights (about 1.2 GB).
set -e
cd "$(dirname "$0")"
mkdir -p weights
HF=https://huggingface.co/Amanvir
get() { [ -f "weights/$1" ] || { curl -fL "$2" -o "weights/$1.part" && mv "weights/$1.part" "weights/$1"; }; }
get vsr.json $HF/LRS3_V_WER19.1/resolve/main/model.json
get vsr.pth  $HF/LRS3_V_WER19.1/resolve/main/model.pth
get lm.json  $HF/lm_en_subword/resolve/main/model.json
get lm.pth   $HF/lm_en_subword/resolve/main/model.pth
get face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
sha256sum -c <<EOF
e740cef369abeabd0ba2c18e37a0661342e1d94d432d6caa77755a11821d8fe3  weights/vsr.pth
c75aa39020dec98f432c8689b145d3f4cc407d4daa90a0c64202386c34f83c18  weights/lm.pth
EOF
if command -v uv >/dev/null; then
    [ -d .venv ] || uv venv .venv
    VIRTUAL_ENV="$PWD/.venv" uv pip install -r requirements.txt
else
    [ -d .venv ] || python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
fi
echo "Done. Run: .venv/bin/python live.py"
