#!/usr/bin/env bash
# make_release.sh NAME TOOLCHAIN_DIR GEOMETRY:BUILD_DIR[:TP_BUILD_DIR] [GEOMETRY:BUILD_DIR[:TP_BUILD_DIR] ...]
#
# Freeze engine builds into ONE release, release/NAME: the engine programs of every model shape and the libraries
# they load (copied, not linked), the server (serve/), the tools, the engine's data files, llama.cpp's gguf-py, a
# Python venv, BUILDINFO and MANIFEST.sha256.  Nothing in the release points back into engine/ or the build folders,
# so later builds cannot change what a running server uses.  install.sh calls this; you rarely need to run it by hand.
#
#   NAME           release folder name, e.g. xeway-1.1.3
#   TOOLCHAIN_DIR  the DPC++ install the engines were built with (holds lib/libsycl.so.*)
#   GEOMETRY:BUILD_DIR[:TP_BUILD_DIR]
#                  one model shape the engine is compiled for (-DSTRATA_GEOMETRY: flash_next, qwen4_35b_a3b), the
#                  CMake build folder of that shape (holds xestrata-engine, xestrata-vision, ...) and, optionally, the
#                  build of the same source for its halved shape (GEOMETRY_tp2), whose engine goes in as
#                  xestrata-engine-tp2, the tensor layout's (xeway set ID layout tensor).
#                  The first shape's programs go in engine/ (with the libraries, the image engine and
#                  xestrata-device); every other shape's in engine-GEOMETRY/, which loads engine/lib.
#
# The form before 1.1.3 (one shape a release) still works:
#   TP_BUILD_DIR=... make_release.sh NAME BUILD_DIR TOOLCHAIN_DIR [GEOMETRY]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
N=${1:?usage: make_release.sh NAME TOOLCHAIN_DIR GEOMETRY:BUILD_DIR[:TP_BUILD_DIR] ...}
shift
SPECS=()
if [ $# -ge 2 ] && [ -x "$1/xestrata-engine" ]; then      # the old form: BUILD_DIR TOOLCHAIN_DIR [GEOMETRY]
    TC=$(cd "$2" && pwd -P)
    SPECS=("${3:-flash_next}:$1${TP_BUILD_DIR:+:$TP_BUILD_DIR}")
else
    TC=$(cd "${1:?toolchain dir}" && pwd -P)
    shift
    SPECS=("$@")
fi
[ "${#SPECS[@]}" -ge 1 ] || { echo "no GEOMETRY:BUILD_DIR given" >&2; exit 1; }
E="${XEWAY_ENGINE_SRC:-$HERE/engine}"   # XEWAY_ENGINE_SRC: another engine tree (a rebase's) for serve/, tools/, data/
D="$HERE/release/$N"
PY=${PYTHON:-python3}

[ -e "$D" ] && { echo "release/$N exists: not overwriting (remove it first to rebuild)" >&2; exit 1; }
for s in "${SPECS[@]}"; do
    IFS=: read -r g b tp <<<"$s"
    [ -n "$g" ] && [ -x "$b/xestrata-engine" ] || { echo "$s: $b/xestrata-engine not found: build the engine first" >&2; exit 1; }
    [ -z "$tp" ] || [ -x "$tp/xestrata-engine" ] || { echo "$s: $tp/xestrata-engine not found" >&2; exit 1; }
done

mkdir -p "$D/engine/lib"
GEOMS=""
FIRST_B=""
FEATURES_ALL=""
features_of() {   # what xeway may offer for an engine folder (xeway release_has): the engines' own strings tell
    local d=$1 f=""
    grep -q STRATA_SHARE_PIECE "$d/xestrata-engine" && f="$f shared-pass"
    # Hy4.1-Flash's native ordinary-projection refusal; generic hy_v4_flash also occurs in older engines.
    if grep -qa "F32 ordinary projections are refused by the Hy4-flash native block" "$d/xestrata-engine"; then
        f="$f hy4flash"
        grep -qa "plain model: --kv int8 needs kv_lora_rank a multiple of 64" "$d/xestrata-engine" && f="$f hy4flash-kv-int8"
        if [ -f "$E/tools/hy4flash_mtp_q8.py" ] && grep -qa "Hy4-flash's MTP block drafts" "$d/xestrata-engine"; then
            f="$f hy4flash-mtp"
        fi
        if grep -qaE "nemochonk(,| and) hy_v4_flash" "$d/xestrata-engine" && \
           grep -qa "plain model: --ple-gguf:" "$d/xestrata-engine" && \
           [ -x "$d/xestrata-vision" ] && grep -qa "hy_v4_flash projector tensors" "$d/xestrata-vision"; then
            f="$f hy4flash-vision"
        fi
    fi
    # layers whose gate and up experts differ in type: the engine reads their packs (xs3) and the packer writes them
    grep -qa "XeStrata's xs1-xs3" "$d/xestrata-engine" && grep -q '"xs3[:"]' "$E/tools/iq_pack.py" && f="$f mixed-experts"
    # NemoChonk's runner with MXFP4 experts (the catalog's "needs"), plus Pixtral vision when built in
    if grep -rqa "nemochonk: the MXFP4 experts' layout" "$d/xestrata-engine"; then
        f="$f nemochonk"
        grep -qa "plain model: --kv takes fp16 or int8 for NemoChonk" "$d/xestrata-engine" && f="$f nemochonk-kv-int8"
        # the runtime gate too: plain_generate.cpp's --vision arch allowlist must name nemochonk, or the engine
        # silently turns --vision off at startup and every image request 400s (found in Phase 4 window 3)
        if grep -qa "the model has no \[IMG\] token" "$d/xestrata-engine" && \
           grep -qaE "muse-glimmer(,| and) nemochonk" "$d/xestrata-engine" && \
           [ -x "$d/xestrata-vision" ] && grep -qa "Pixtral image sides" "$d/xestrata-vision" && \
           [ -f "$E/serve/mistral5.py" ] && grep -q "def expand_image_ids" "$E/serve/mistral5.py"; then
            f="$f nemochonk-vision"
        fi
    fi
    # Muse Glimmer 1.5 multimodal runner (text + GPU/staged/CPU vision + paired-frame video + ATEM server dialect)
    if grep -qa "muse-glimmer" "$d/xestrata-engine" && \
       [ -x "$d/xestrata-vision" ] && grep -qa "ENCV requires a muse-glimmer-1.5" "$d/xestrata-vision" && \
       [ -f "$E/serve/glimmer_dialect.py" ]; then
        f="$f glimmer"
        # DFlash2 GGUF->DF2P pack path + H=6656 / V=202048 drafter kernel
        if grep -qa "df2_conv_rms_quant" "$d/xestrata-engine" && \
           [ -f "$E/tools/dflash2_pack.py" ] && grep -q -- "--from-gguf" "$E/tools/dflash2_pack.py"; then
            f="$f glimmer-dflash"
        fi
    fi
    # DeepSeek-V4.1-Flash-1214's runner (arch deepseek41: the plain engine's compressed-KV/indexer/Engram block).  The
    # shape refusal is compiled in only with plain_ds41.cpp, so it says the runner is there.  What it still lacks is
    # not a feature: --vision's arch allowlist leaves it out and no --draft takes its DSpark file (docs/
    # DEEPSEEK_V41_FLASH_1214_IMPLEMENTATION.md, E3/E4), so neither is advertised.
    if grep -qa "a DeepSeek-V4.1-Flash shape this engine's kernels are not built for" "$d/xestrata-engine" && \
       [ -f "$E/serve/server.py" ]; then
        f="$f deepseek41"
        # its Engram table in a GGUF of its own (--engram-gguf): ISTA-DASLab's GSQ-RCO part, read by row
        grep -qa -- "--engram-gguf" "$d/xestrata-engine" && f="$f deepseek41-engram"
        # native DeepSeek-V4.1 vision (deepseek4v ViT + 3x3 aligner + dynamic/CPU loan + GENI)
        if grep -qa "hy_v4_flash and deepseek41" "$d/xestrata-engine" && \
           [ -x "$d/xestrata-vision" ] && grep -qa "DeepSeek-V4.1 image sides" "$d/xestrata-vision"; then
            f="$f deepseek41-vision"
        fi
        # native DeepSeek-V4.1 DSpark drafter (mtp.0..2 sidecar under <pack>/dspark)
        grep -qa "DeepSeek-V4.1 DSpark drafter loaded" "$d/xestrata-engine" && f="$f deepseek41-dspark"
    fi
    if [ -x "$d/xestrata-engine-tp2" ]; then
        f="$f tensor-parallel"
        # the conversation cache on tensor parallel (xeway's tensor layout keeps it where this is listed), and its files
        grep -qaE "the conversation cache needs (both halves|every rank's slice) of the draft layer" "$d/xestrata-engine-tp2" && f="$f tensor-cache"
        grep -qa -- "--conversation-save needs the conversation cache" "$d/xestrata-engine-tp2" && f="$f tensor-save"
    fi
    echo "$f"
}
for s in "${SPECS[@]}"; do
    IFS=: read -r g b tp <<<"$s"
    b=$(cd "$b" && pwd -P)
    if [ -z "$FIRST_B" ]; then
        FIRST_B=$b
        ED="$D/engine"
        progs="xestrata-engine xestrata-vision xestrata-image xestrata-device"
    else
        ED="$D/engine-$g"
        mkdir -p "$ED"
        ln -s ../engine/lib "$ED/lib"
        progs="xestrata-engine xestrata-vision xestrata-device"
    fi
    for x in $progs; do
        if [ -f "$b/$x" ]; then install -m 755 "$b/$x" "$ED/$x"; fi
    done
    ln -s xestrata-engine "$ED/strata"
    if [ -n "$tp" ]; then install -m 755 "$tp/xestrata-engine" "$ED/xestrata-engine-tp2"; fi
    # XeStrata 0.2.23 on: each build's SYCL device code is in shared libraries of its own (libxestrata_dev_*.so),
    # compiled for that build's model shape, so each shape (and its tensor-parallel build) gets its own folder of them
    shopt -s nullglob
    dl=("$b"/libxestrata_dev_*.so)
    if [ ${#dl[@]} -gt 0 ]; then mkdir -p "$ED/devlib" && cp -L "${dl[@]}" "$ED/devlib/"; fi
    if [ -n "$tp" ]; then
        dl=("$tp"/libxestrata_dev_*.so)
        if [ ${#dl[@]} -gt 0 ]; then mkdir -p "$ED/devlib-tp2" && cp -L "${dl[@]}" "$ED/devlib-tp2/"; fi
    fi
    shopt -u nullglob
    GEOMS="$GEOMS $g"
done

# The libraries the programs load: oneDNN from the first build, the SYCL runtime and its Level Zero adapters from the
# toolchain.  The programs' RPATH is set to $ORIGIN/lib so they find them there (engine-*/lib links to engine/lib).
shopt -s nullglob
for f in "$FIRST_B"/onednn/lib/libdnnl.so* \
         "$TC"/lib/libsycl.so* "$TC"/lib/libumf.so* "$TC"/lib/libur_loader.so* \
         "$TC"/lib/libur_adapter_level_zero*.so*; do
    case "$f" in *-gdb.py) continue ;; esac
    cp -L "$f" "$D/engine/lib/$(basename "$f")"
done
shopt -u nullglob
RP=$(mktemp --suffix=.cmake)
trap 'rm -f "$RP"' EXIT
echo 'file(RPATH_SET FILE "${F}" NEW_RPATH "${R}")' > "$RP"
set_rpath() {   # set_rpath FILE RPATH
    if command -v patchelf >/dev/null; then      # patchelf can add an RPATH to a program that has none
        patchelf --set-rpath "$2" "$1" || echo "warning: could not set the RPATH of $1" >&2
    else
        "${CMAKE:-cmake}" -DF="$1" -DR="$2" -P "$RP" || echo "warning: could not set the RPATH of $1" >&2
    fi
}
for x in "$D"/engine*/xestrata-*; do
    dev=devlib; case "$x" in *-tp2) dev=devlib-tp2 ;; esac
    if [ -d "$(dirname "$x")/$dev" ]; then set_rpath "$x" "\$ORIGIN/$dev:\$ORIGIN/lib"; else set_rpath "$x" '$ORIGIN/lib'; fi
done
for x in "$D"/engine*/devlib*/*.so; do set_rpath "$x" '$ORIGIN:$ORIGIN/../lib'; done
missing=$(for x in "$D"/engine*/xestrata-*; do ldd "$x" 2>/dev/null | grep 'not found' || true; done | sort -u)
if [ -n "$missing" ]; then
    echo "warning: libraries not found for the engine programs:" >&2
    echo "$missing" >&2
fi

rsync -a --exclude __pycache__ --exclude '*.pyc' "$E/serve/" "$D/serve/"
rsync -a --exclude __pycache__ --exclude '*.pyc' "$E/tools/" "$D/tools/"
rsync -a "$E/data/" "$D/data/"
if [ -d "$E/third_party/main/llama.cpp/gguf-py" ]; then
    mkdir -p "$D/third_party/main/llama.cpp"
    rsync -a --exclude __pycache__ "$E/third_party/main/llama.cpp/gguf-py/" "$D/third_party/main/llama.cpp/gguf-py/"
fi
# other projects' files the server and the tools load at run time, each folder whole (its license with it): the web
# page's font, formulas and diagrams, the translation APIs' language detection, strata_inspect.py's reader.  They are in
# the repository, so a missing one is an error: the page would only fall back in silence.
for t in outfit katex mermaid py3langid quantscope; do
    [ -d "$E/third_party/main/$t" ] || { echo "engine/third_party/main/$t is missing" >&2; exit 1; }
    mkdir -p "$D/third_party/main/$t"
    rsync -a --exclude __pycache__ --exclude '*.pyc' "$E/third_party/main/$t/" "$D/third_party/main/$t/"
done
cp "$E/requirements.txt" "$D/"

echo "release/$N: creating the Python venv ..."
"$PY" -m venv "$D/.venv"
"$D/.venv/bin/python" -m pip install --quiet --upgrade pip
"$D/.venv/bin/python" -m pip install --quiet -r "$D/requirements.txt"

VERSION=$(cat "$HERE/VERSION" 2>/dev/null || echo unknown)
{
    echo "release:      $N ($(date -Is))"
    echo "xeway:        $VERSION"
    echo "engine:       $(sha256sum "$D/engine/xestrata-engine" | cut -c1-64)"
    echo "engine says:  $(LD_LIBRARY_PATH="$D/engine/lib" "$D/engine/xestrata-engine" --version 2>/dev/null | head -1)"
    echo "source:       engine/ (XeStrata xe0.2.23-3 + XeMaya + XeWay patches)"
    echo "compiler:     $("$TC/bin/clang++" --version 2>/dev/null | head -1), free mode"
    # every shape the release runs, engine/'s first (xeway release_geometries, engine_dir)
    echo "geometry:    $GEOMS"
    for d in "$D"/engine-*/; do
        [ -d "$d" ] || continue
        d=${d%/}
        echo "$(basename "$d"): $(sha256sum "$d/xestrata-engine" | cut -c1-64)"
    done
    # the features every shape's engines have (a config's release_has asks of its release)
    F=""
    first=1
    for d in "$D"/engine "$D"/engine-*; do
        [ -d "$d" ] || continue
        f=$(features_of "$d")
        if [ "$first" -eq 1 ]; then F=$f; first=0
        else F=$(for w in $F; do case " $f " in *" $w "*) printf ' %s' "$w" ;; esac; done); fi
    done
    echo "features:    $F"
} > "$D/BUILDINFO"
( cd "$D" && shopt -s nullglob && dirs=(engine engine-* serve tools data) &&
  find "${dirs[@]}" -type f ! -name '*.pyc' -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256 )
echo "release/$N:"
cat "$D/BUILDINFO"
du -sh "$D"
