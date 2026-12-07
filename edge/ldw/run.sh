#!/usr/bin/env bash
# Lane departure reference: run TwinLiteNet+ over videos in Docker and write per-frame lane geometry (JSON lines).
#   edge/ldw/run.sh export                         # once: TwinLiteNet+ .pth -> ONNX (needs TwinLiteNet+ code and weights, see LANE_ROOT)
#   edge/ldw/run.sh comma  [SEGMENT_DIR ...]       # comma2k19 segments (video.hevc -> mp4 with the host's ffmpeg);
#                                                  default: the list in $LDW_DIR/comma_eval_segments.txt
#   edge/ldw/run.sh vn     [VIDEO ...]             # Vietnamese drives (default: every mp4 in $FOOTAGE)
# Then the decision and the scores (standard library only):  python3 -m edge.ldw.evaluate
# Env: LDW_DIR (output dir), LANE_ROOT (a checkout with vendor/twinlitenetplus and export/*.pth),
#      FOOTAGE (Vietnamese drives), LDW_SIZE (nano|small|medium, default small), LDW_FPS_COMMA / LDW_FPS_VN,
#      LDW_VN_MAX_S (seconds of each Vietnamese video, default 600: the first 10 min of each long drive; 0 = all).
set -euo pipefail
cd "$(dirname "$0")/../.."
LDW_DIR=${LDW_DIR:-"data/ldw"}
LANE_ROOT=${LANE_ROOT:-}
FOOTAGE=${FOOTAGE:-"footage"}
SIZE=${LDW_SIZE:-small}
IMAGE=ldw-perception
docker image inspect $IMAGE >/dev/null 2>&1 || docker build --platform linux/arm64 -t $IMAGE edge/ldw
RUN=(docker run --rm --cpus 4 --memory 8g -v "$PWD":/repo:ro -v "$LDW_DIR":/data/ldw -v "$FOOTAGE":/footage:ro $IMAGE)

case "${1:-}" in
  export)
    docker run --rm --cpus 4 --memory 8g -v "$PWD":/repo:ro -v "$LANE_ROOT":/lane:ro -v "$LDW_DIR":/data/ldw $IMAGE \
      python -W ignore -m edge.ldw.export_onnx --out-dir /data/ldw/models | tee "$LDW_DIR/models/export.json" ;;
  comma)
    shift
    # default: the evaluation list (comma_eval_segments.txt, one segment folder name per line)
    segs=("$@")
    [ ${#segs[@]} -gt 0 ] || mapfile -t segs < <(sed "s|^|$LDW_DIR/comma2k19/|" "$LDW_DIR/comma_eval_segments.txt")
    for d in "${segs[@]}"; do
      name=$(basename "$d"); out="$LDW_DIR/runs/comma/$name.jsonl"
      [ -f "$d/video.hevc" ] || { echo "skip $name (no video yet)"; continue; }
      [ -s "$out.done" ] && continue
      [ -f "$d/video.mp4" ] || ffmpeg -v error -y -r 20 -i "$d/video.hevc" -c copy "$d/video.mp4"
      mkdir -p "$LDW_DIR/runs/comma"
      "${RUN[@]}" python -m edge.ldw.run_video "/data/ldw/comma2k19/$name/video.mp4" --out "/data/ldw/runs/comma/$name.jsonl" \
        --camera comma --size "$SIZE" --fps "${LDW_FPS_COMMA:-10}" --video-fps 20 > "$out.done"
    done ;;
  vn)
    shift
    vids=("$@")
    [ ${#vids[@]} -gt 0 ] || mapfile -t vids < <(ls "$FOOTAGE"/*.mp4)
    mkdir -p "$LDW_DIR/runs/vn"
    for v in "${vids[@]}"; do
      name=$(basename "$v" .mp4); out="$LDW_DIR/runs/vn/$name.jsonl"
      [ -s "$out.done" ] && continue
      "${RUN[@]}" python -m edge.ldw.run_video "/footage/$name.mp4" --out "/data/ldw/runs/vn/$name.jsonl" \
        --camera dashcam --size "$SIZE" --fps "${LDW_FPS_VN:-5}" --duration "${LDW_VN_MAX_S:-600}" > "$out.done"
    done ;;
  *) echo "usage: $0 export|comma|vn" >&2; exit 2 ;;
esac
