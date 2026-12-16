#!/usr/bin/env bash
# bundle-runpath.sh <bundle dir>: give every ELF file in an AliceVision bundle one RUNPATH to the bundle's lib
# ($ORIGIN/../lib from bin, $ORIGIN in lib), then check that every aliceVision binary finds its libraries with no
# LD_LIBRARY_PATH. Run by build-alicevision.sh and build-alicevision-cuda.sh after their bundle step, once nothing else
# is copied into the bundle.
#
# Through 0.4.7 nothing in a Linux bundle ran without LD_LIBRARY_PATH=<bundle>/lib, which the pairing wrappers set, so it
# never showed inside Meshroom. Three causes: AliceVision wrote $ORIGIN with a literal backslash (apply_hip_patch.py 3d,
# alicevision/AliceVision#2300); the bundle target's fixup_bundle() removes the RUNPATH of every library it copies
# (CMake's BundleUtilities does file(RPATH_REMOVE) on Linux); and many of the deps' libraries never had one (Boost, Draco:
# 42 of the USD deps), while others name the build machine's deps prefix. CMake cannot add a RUNPATH to a file that has
# none, hence patchelf. libcuda belongs to the host driver (build-alicevision-cuda.sh drops it from the bundle), so it may
# be missing on the build box.
set -euo pipefail
B="${1:?usage: bundle-runpath.sh <bundle dir>}"
command -v patchelf > /dev/null || { echo "patchelf is needed to set the bundle's RUNPATHs (apt install patchelf / dnf install patchelf)" >&2; exit 1; }
[ -d "$B/bin" ] && [ -d "$B/lib" ] || { echo "$B has no bin/ and lib/" >&2; exit 1; }
B=$(cd "$B" && pwd)

n=0
while IFS= read -r -d '' f; do
  [ "$(od -An -tx1 -N4 "$f" | tr -d ' \n')" = 7f454c46 ] || continue   # ELF
  [ -n "$(readelf -d "$f" 2>/dev/null | grep '(NEEDED)' || true)" ] || continue   # not grep -q: SIGPIPE under pipefail
  rel=$(realpath --relative-to="$(dirname "$f")" "$B/lib")
  if [ "$rel" = . ]; then rp='$ORIGIN'; else rp="\$ORIGIN/$rel"; fi
  patchelf --set-rpath "$rp" "$f" || { echo "patchelf could not set the RUNPATH of $f" >&2; exit 1; }
  n=$((n + 1))
done < <(find "$B/bin" "$B/lib" -type f -print0)

miss=""
for f in "$B"/bin/aliceVision_*; do
  [ -f "$f" ] && [ ! -L "$f" ] || continue
  m=$(env -i ldd "$f" 2>/dev/null | awk '/not found/ && $1 !~ /^libcuda\.so/ {print $1}' | tr '\n' ' ' || true)
  [ -n "$m" ] && miss="$miss$(basename "$f"): $m; "
done
[ -z "$miss" ] || { echo "binaries that miss a library with no LD_LIBRARY_PATH: $miss" >&2; exit 1; }
echo "RUNPATH set on $n ELF files; every aliceVision binary finds its libraries in the bundle alone"
