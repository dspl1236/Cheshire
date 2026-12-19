#!/usr/bin/env bash
# Pack a Linux HIP bundle built on the WSL box into the release tarball, after the checks that
# have each caught a bad bundle before.
#
#   scripts/linux/wsl-pack-bundle.sh <install prefix> <out.tar.gz>
#   e.g.  wsl-pack-bundle.sh /opt/AliceVision_hip_031 /mnt/d/MMI/cheshire/build/release/0.3.1/cheshire-alicevision-hip-linux-x64-rocm7.2.tar.gz
#
# Promoted from build/wsl_pack_release_*.sh, which was gitignored - the only record of how the
# Linux artifact was packed lived outside the repository.
#
#  * The HSA runtime. A WSL build box carries the WSL flavour of libhsa-runtime64 (it probes
#    /dev/dxg, never /dev/kfd, and is under 3 MB); a bundle shipping it fails hsa_init with
#    OUT_OF_RESOURCES on a real Linux box (docs/06). build-alicevision.sh swaps it at bundle time;
#    this checks the swap took and does it again from the standard runtime if not.
#  * PopSift must be present, be the HIP one, and carry code objects - the pairing script declines
#    GPU SIFT silently without it, and v0.3.0's CUDA bundle shipped with a name the script did not
#    match.
#  * The tarball root is bundle/, which everything downstream (house-pc's tooling, meshroom-pair.sh)
#    expects.
set -u
PREFIX="${1:?install prefix, e.g. /opt/AliceVision_hip_031}"
OUT="${2:?output tarball path}"
B="$PREFIX/bundle"
STD="${CHESHIRE_HSA_RUNTIME:-/mnt/d/MMI/cheshire/build/libhsa-runtime64.so.1.18.70200}"
[ -d "$B/bin" ] || { echo "no bundle at $B"; exit 1; }
fail=0
note() { printf "  %-6s %s\n" "$1" "$2"; [ "$1" = FAIL ] && fail=1; return 0; }

echo "=== checking $B"
rt=$(ls "$B"/lib/libhsa-runtime64.so.1.* 2>/dev/null | grep -v '\.so\.1$' | head -1)
if [ -z "$rt" ]; then
  note FAIL "no libhsa-runtime64 in the bundle"
elif grep -a -q "/dev/dxg" "$rt" && [ "$(stat -c %s "$rt")" -lt 3000000 ]; then
  if [ -f "$STD" ]; then
    cp -f "$STD" "$rt" && ln -sfn "$(basename "$rt")" "$B/lib/libhsa-runtime64.so.1"
    note ok "HSA runtime was the WSL one; replaced with $(basename "$STD") ($(stat -c %s "$rt") bytes)"
  else
    note FAIL "HSA runtime is the WSL one and no standard runtime at $STD to swap in"
  fi
else
  note ok "HSA runtime is the standard one ($(basename "$rt"), $(stat -c %s "$rt") bytes)"
fi

ps="$B/lib/libpopsift.so"
if [ ! -f "$ps" ]; then
  note FAIL "no libpopsift.so - GPU SIFT will not pair"
elif readelf -d "$ps" 2>/dev/null | grep -q cudart; then
  note FAIL "libpopsift.so needs libcudart: that is the CUDA PopSift in a HIP bundle"
else
  n=$(grep -ac 'amdhsa--' "$ps")
  [ "$n" -gt 0 ] && note ok "libpopsift.so is HIP, $n code-object markers, $(stat -c %s "$ps") bytes" \
                 || note FAIL "libpopsift.so carries no HIP code objects"
fi

# ... and the feature library must actually link it. libpopsift.so in lib/ proves nothing on its own:
# the v0.3.2 CUDA zip carried popsift.dll beside a feature library built with
# ALICEVISION_USE_POPSIFT=OFF, and build-alicevision.sh defaulted CHESHIRE_POPSIFT to OFF until 0.3.6.
# The HIP PopSift's soname is the plain libpopsift.so (a versioned one is the CUDA build, refused below).
feat=$(for f in "$B"/lib/libaliceVision_feature.so*; do [ -f "$f" ] && [ ! -L "$f" ] && echo "$f"; done | head -1)
if [ -z "$feat" ]; then
  note FAIL "no libaliceVision_feature.so in the bundle"
elif readelf -d "$feat" 2>/dev/null | grep -qE 'NEEDED.*\[libpopsift\.so'; then
  note ok "GPU SIFT: $(basename "$feat") needs libpopsift"
else
  note FAIL "$(basename "$feat") does not need libpopsift: built with ALICEVISION_USE_POPSIFT=OFF (no PopSift found at build time?)"
fi

# No kernel may need hostcall (device printf and the like): Linux will not dispatch one on a machine without
# PCIe atomics. 0.4.5 shipped PopSIFT v0.10.0's orientation kernel with a debug printf; on lgpu-pc (an FX-8120
# board) it never ran, no keypoint got an orientation, and featureExtraction segfaulted (docs/14).
hc=$(python3 "$(dirname "$0")/../check_hostcall.py" "$B/lib" 2>&1)
if [ $? -eq 0 ]; then
  note ok "no kernel needs hostcall ($(echo "$hc" | grep -c '^  ok') libraries with GPU code)"
else
  echo "$hc" | grep -v '^  ok'
  note FAIL "kernels that need hostcall, which do not launch without PCIe atomics (scripts/check_hostcall.py)"
fi

dm="$B/lib/libaliceVision_depthMap_cuda.so.3.4"
if [ -f "$dm" ]; then
  note ok "depthMap: amdhsa=$(grep -ac 'amdhsa--' "$dm") clamp=$(grep -ac 'exceeds this device' "$dm") ($(stat -c %s "$dm") bytes)"
else
  note FAIL "no $dm"
fi
# Anything in the bundle that needs the CUDA runtime, or the CUDA PopSift's versioned soname, is a
# CUDA object in a HIP bundle. Every ELF file, not just the featureExtraction executable: the CUDA
# linkage from the 2026-09-20 poisoned tree sat in libaliceVision_feature.so (NEEDED
# libpopsift.so.0.10.0), and the first version of this check read only the executable - which
# needs neither - and passed a contaminated bundle on its first run.
bad_elf=$(for f in "$B"/bin/* "$B"/lib/*.so*; do
  [ -f "$f" ] && [ ! -L "$f" ] || continue
  readelf -d "$f" 2>/dev/null | grep -qE 'NEEDED.*(libcudart|libpopsift\.so\.[0-9])' && basename "$f"
done | tr '\n' ' ')
[ -z "$bad_elf" ] && note ok "no ELF in the bundle needs libcudart or a versioned libpopsift" \
                  || note FAIL "CUDA linkage in a HIP bundle: $bad_elf"
# A RUNPATH with a literal "\$ORIGIN", as AliceVision wrote it through 0.4.7 (apply_hip_patch.py 3d,
# alicevision/AliceVision#2300): the loader takes it as a directory of that name, and nothing runs without
# LD_LIBRARY_PATH. The pairing wrappers set that, so inside Meshroom it never showed.
esc=$(for f in "$B"/bin/* "$B"/lib/*.so*; do
  [ -f "$f" ] && [ ! -L "$f" ] || continue
  readelf -d "$f" 2>/dev/null | grep -qE 'R(UN)?PATH.*\\\$ORIGIN' && basename "$f"
done | wc -l)
[ "$esc" = 0 ] && note ok "no ELF in the bundle has an escaped \$ORIGIN in its RUNPATH" \
               || note FAIL "$esc ELF files have a RUNPATH with a literal \\\$ORIGIN (src/CMakeLists.txt; apply_hip_patch.py 3d)"
# ...and every aliceVision binary finds its libraries in the bundle alone, with no LD_LIBRARY_PATH: the RUNPATHs
# build-alicevision.sh sets after fixup_bundle() has removed the libraries' own.
alone=$(for f in "$B"/bin/aliceVision_*; do
  [ -f "$f" ] && [ ! -L "$f" ] || continue
  env -i ldd "$f" 2>/dev/null | grep -q "not found" && basename "$f"
done | wc -l)
[ "$alone" = 0 ] && note ok "every aliceVision binary finds its libraries with no LD_LIBRARY_PATH" \
                 || note FAIL "$alone aliceVision binaries miss a library with no LD_LIBRARY_PATH (RUNPATHs: build-alicevision.sh)"
# comgr has to be a REAL file of library size, not merely a name. HIP dlopens it to load code
# objects; without it every device call reports hipErrorNoDevice. The 2026-09-20 0.3.1 bundle
# carried libamd_comgr.so.3.0.0 as a 21-byte dangling symlink - the tarball was 56 MB short and the
# bundle saw no GPU - and the first version of this check, an `ls` on the name, passed it.
cg=$(readlink -f "$B/lib/libamd_comgr.so.3" 2>/dev/null)
if [ -z "$cg" ] || [ ! -f "$cg" ]; then
  note FAIL "libamd_comgr.so.3 is missing or a dangling symlink (HIP dlopens it; no GPU without it)"
elif [ "$(stat -c %s "$cg")" -lt 50000000 ]; then
  note FAIL "libamd_comgr resolves to $(basename "$cg") of only $(stat -c %s "$cg") bytes; the library is ~150 MB"
else
  note ok "comgr: $(basename "$cg"), $(( $(stat -c %s "$cg") / 1048576 )) MB, a real file"
fi
# The sensor database must be the file scripts/sensordb.cmake pins. AliceVision 3.4.0 installs it only when the build asks
# for it, and an install prefix keeps an older copy through later installs, so a prefix built before 3.4.0 still held one
# while a clean build would have shipped none (2026-12-19). Checked by hash, as package_windows.py does.
db="$B/share/aliceVision/cameraSensors.db"
want=$(sed -n 's/.*CHESHIRE_SENSORDB_SHA256 *"\([0-9a-f]\{64\}\)".*/\1/p' "$(dirname "$0")/../sensordb.cmake")
if [ ! -f "$db" ]; then
  note FAIL "no share/aliceVision/cameraSensors.db (configure with -C scripts/sensordb.cmake, as build-alicevision.sh does)"
elif [ -z "$want" ] || [ "$(sha256sum "$db" | cut -c1-64)" != "$want" ]; then
  note FAIL "cameraSensors.db is not the sensordb file scripts/sensordb.cmake pins: build, install and bundle again"
else
  note ok "sensor database: the pinned sensordb file"
fi

[ "$fail" = 1 ] && { echo "=== not packing"; exit 1; }
echo "=== packing -> $OUT"
mkdir -p "$(dirname "$OUT")"
rm -f "$OUT"
tar -C "$PREFIX" -czf "$OUT" bundle
printf "  %s  (%d MB)\n" "$OUT" "$(( $(stat -c %s "$OUT") / 1048576 ))"
echo "  sha256: $(sha256sum "$OUT" | cut -c1-64)"
