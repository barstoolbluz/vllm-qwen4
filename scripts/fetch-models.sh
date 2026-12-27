#!/usr/bin/env bash
# Download pinned model revisions and verify each large file's SHA-256.
# Usage: fetch-models [nvfp4] [q4_k_xl] [iq4_xs]   (default: all)
set -euo pipefail
: "${QWEN4_MODELS_DIR:?set it, or run this through the flake}"

MODELS_DIR=$QWEN4_MODELS_DIR
HF=https://huggingface.co

NVFP4_REPO=local-inference-lab/Qwen4-35B-A3B-NVFP4
NVFP4_REV=79ff2f57e1debb9133b79db88fccacb63019268c
GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF
GGUF_REV=3260a77d6f04ad2a5b227b1915b6a1d148140fad

# fetch_file <destination> <url base> <path> <size> <sha256 or ->
fetch_file() {
  set -euo pipefail
  local out="$1/$3" url="$2/$3" size=$4 sha=$5
  if [[ -f $out && $(stat -c %s "$out") == "$size" ]]; then
    echo "have  $3"
    return
  fi
  mkdir -p "$(dirname "$out")"
  echo "fetch $3 ($size bytes)"
  curl -fsSL --retry 10 --retry-all-errors -C - -o "$out.part" "$url"
  if [[ $sha != - ]]; then
    echo "$sha  $out.part" | sha256sum --check --quiet
  fi
  mv "$out.part" "$out"
}
export -f fetch_file

# fetch_repo <repo> <revision> <destination> <path regex>
fetch_repo() {
  local repo=$1 rev=$2 dest=$3 regex=$4
  mkdir -p "$dest"
  curl -fsSL --retry 5 "$HF/api/models/$repo/revision/$rev?blobs=true" |
    jq -r --arg re "$regex" \
      '.siblings[] | select(.rfilename | test($re)) | .rfilename, .size, (.lfs.sha256 // "-")' |
    xargs -d '\n' -n 3 -P "${QWEN4_FETCH_JOBS:-4}" \
      bash -c 'fetch_file "$@"' _ "$dest" "$HF/$repo/resolve/$rev"
  echo "$repo@$rev" > "$dest/REVISION"
}

[[ $# -gt 0 ]] || set -- nvfp4 q4_k_xl iq4_xs
for target in "$@"; do
  case $target in
    nvfp4)   fetch_repo "$NVFP4_REPO" "$NVFP4_REV" "$MODELS_DIR/Qwen4-35B-A3B-NVFP4" '.' ;;
    q4_k_xl) fetch_repo "$GGUF_REPO" "$GGUF_REV" "$MODELS_DIR/Qwen4-35B-A3B-GGUF" '^UD-Q4_K_XL/' ;;
    iq4_xs)
      # Shard 2 (the n-gram table) is byte-identical across the 4-bit variants.
      base="$MODELS_DIR/Qwen4-35B-A3B-GGUF"
      shared="$base/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
      link="$base/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
      if [[ -f $shared && ! -e $link ]]; then
        mkdir -p "$base/UD-IQ4_XS"
        ln "$shared" "$link"
      fi
      fetch_repo "$GGUF_REPO" "$GGUF_REV" "$base" '^UD-IQ4_XS/'
      ;;
    *) echo "unknown target: $target" >&2; exit 2 ;;
  esac
done
echo "all requested models are present"
