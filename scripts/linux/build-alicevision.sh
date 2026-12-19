#!/usr/bin/env bash
# Cheshire Linux: build AliceVision with the HIP depth-map backend against the superbuild
# dependencies (scripts/linux/build-deps.sh) and ROCm in /opt/rocm (ROCM_PATH=/usr for a distribution's ROCm, Fedora's).
# Usage: scripts/linux/build-alicevision.sh [configure|build|install|bundle] [gfx list]
#   gfx list default (0.4.4): one generic code object for each family that can still gain chips - gfx10-3-generic
#   (RDNA2: gfx1030-1036, the APUs included), gfx11-generic (RDNA3: gfx1100-1103, gfx1150-1153), gfx12-generic (RDNA4)
#   - so a chip of those families that ships later runs without a rebuild. RDNA1 by name (gfx1010/1011/1012): no new
#   chip will join it, and gfx10-1-generic cannot promise the dot product gfx1011/1012 have (the matcher's dot4u8 needs
#   dot7-insts, which gfx1010 lacks). Vega explicit (gfx900/906, wave64; untested: the ROCm 7.2 runtime may refuse them
#   the way it refuses Polaris). Through 0.4.3 the list named 19 chips (git history). The GPU SIFT library has its
#   own list (build-popsift.sh): the same families, without Vega.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
AV_DEV="$ROOT/third_party/aliceVision"
STEP="${1:-install}"
ARCHS="${2:-gfx900;gfx906;gfx1010;gfx1011;gfx1012;gfx10-3-generic;gfx11-generic;gfx12-generic}"
ROCM="${ROCM_PATH:-/opt/rocm}"
# exported because apply_hip_patch.py's GPU SIFT step reads $ENV{ROCM_PATH} from CMake to put
# ROCm's headers and runtime on aliceVision_feature, which the popsift describer needs.
export ROCM_PATH="$ROCM"
source "$ROOT/scripts/linux/rocm-clang.sh"
AV_DEPS="${AV_DEPS:-/opt/AliceVision_deps}"
AV_BUILD="${AV_BUILD:-$HOME/av-hip-build}"
AV_INSTALL="${AV_INSTALL:-/opt/AliceVision_hip}"
AV_BUNDLE="${AV_BUNDLE:-$AV_INSTALL/bundle}"
# GPU SIFT: a HIP popsift build (scripts/linux/build-popsift.sh). Its lib directory also joins the
# bundle search path so libpopsift.so gets packaged. CHESHIRE_POPSIFT=ON|OFF decides; unset, it is ON
# when a PopSift install is at CHESHIRE_POPSIFT_INSTALL (default build/popsift-linux-install) and OFF
# with a warning otherwise. It used to default to OFF, the trap that shipped a CPU-SIFT CUDA zip in
# v0.3.2 (docs/04): a build that forgot the variable had no GPU SIFT and nothing said so.
# wsl-pack-bundle.sh now refuses such a bundle.
POPSIFT_INSTALL="${CHESHIRE_POPSIFT_INSTALL:-$ROOT/build/popsift-linux-install}"
if [ -z "${CHESHIRE_POPSIFT:-}" ]; then
  if [ -f "$POPSIFT_INSTALL/lib/cmake/PopSift/PopSiftConfig.cmake" ]; then
    CHESHIRE_POPSIFT=ON
    echo "GPU SIFT: PopSift found at $POPSIFT_INSTALL, CHESHIRE_POPSIFT=ON"
  else
    CHESHIRE_POPSIFT=OFF
    echo "WARNING: no PopSift at $POPSIFT_INSTALL: building WITHOUT GPU SIFT (set CHESHIRE_POPSIFT_INSTALL, or CHESHIRE_POPSIFT=OFF to silence this)" >&2
  fi
fi
# A missing PopSift is a hard error, not a fallback. With CHESHIRE_POPSIFT=ON and this directory
# absent, -DPopSift_DIR points nowhere and find_package keeps searching - and found the CUDA
# PopSift cached from a previous configure of the same tree, so a HIP bundle linked
# aliceVision_feature against libpopsift.so.0.10.0 from /opt/popsift-cuda and said nothing
# (2026-09-20). On the WSL box the HIP PopSift is the Windows-side build, reached through /mnt/d;
# build/wsl_av_build.sh sets CHESHIRE_POPSIFT_INSTALL for exactly that reason.
if [ "$CHESHIRE_POPSIFT" = ON ] && [ ! -f "$POPSIFT_INSTALL/lib/cmake/PopSift/PopSiftConfig.cmake" ]; then
  echo "CHESHIRE_POPSIFT=ON but there is no PopSift at $POPSIFT_INSTALL" >&2
  echo "set CHESHIRE_POPSIFT_INSTALL to a HIP PopSift install (scripts/linux/build-popsift.sh)" >&2
  exit 1
fi
# USD (after 0.4.7): Meshroom 2026.1 passes the SfM between nodes as .usda files, which a build without USD cannot read
# or write. The deps carry it when build-deps.sh built them with USD (pxrConfig.cmake at the prefix's root, where the
# superbuild's usd.cmake installs it). CHESHIRE_USD=ON|OFF decides; unset, it follows the deps, with a warning when
# they have none. ON with deps that lack it is an error, not a quiet build without it.
if [ -z "${CHESHIRE_USD:-}" ]; then
  if [ -f "$AV_DEPS/pxrConfig.cmake" ]; then
    CHESHIRE_USD=ON
    echo "USD: found in $AV_DEPS, CHESHIRE_USD=ON"
  else
    CHESHIRE_USD=OFF
    echo "WARNING: no USD in $AV_DEPS: building WITHOUT USD, which Meshroom 2026.1 needs (deps from build-deps.sh with CHESHIRE_USD=ON)" >&2
  fi
fi
if [ "$CHESHIRE_USD" = ON ] && [ ! -f "$AV_DEPS/pxrConfig.cmake" ]; then
  echo "CHESHIRE_USD=ON but there is no USD (pxrConfig.cmake) in $AV_DEPS" >&2
  exit 1
fi
if [ "$STEP" = bundle ] && ! command -v patchelf > /dev/null; then
  echo "patchelf is needed to set the bundle's RUNPATHs (apt install patchelf / dnf install patchelf)" >&2
  exit 1
fi
JOBS="${JOBS:-$(nproc)}"

# The submodule working tree has Windows line endings, so a diff taken here would rewrite the
# reviewable patch artifact as a 123 MB whole-tree diff. Leave it to the Windows side.
CHESHIRE_SKIP_PATCH_EXPORT=1 python3 "$ROOT/scripts/apply_hip_patch.py"

mkdir -p "$AV_BUILD"
cd "$AV_BUILD"
# TARGET_ARCHITECTURE=none with USE_SSE2=ON: what every Linux release has shipped. With `core`, OptimizeForArchitecture
# cached USE_SSE2 (so ALICEVISION_HAVE_SSE=1: the SSE descriptor distances in feature/metric.hpp and VLFeat's SSE2 code)
# and added its -march=core2 flags only on the configure that computed them; this script's second cmake run (the
# build's) dropped them, so the code was the x86-64 baseline with AliceVision's SSE paths. AliceVision f2447d4 re-applies
# the flags on every run: `core` would now mean -march=core2 with SSE3 and core2 tuning, every binary different and none
# of it gated, and `none` alone would turn the SSE paths off (2026-10-07, docs/04).
# CMAKE_INSTALL_LIBDIR=lib: GNUInstallDirs picks lib64 on Fedora and other distributions that are not Debian's, and the
# install, the bundle (which takes the same directory) and the steps below all expect lib (issue #9). It is what
# Ubuntu gives under /opt already.
# The bundle's library search takes the PopSift install first: an older libpopsift.so left in $AV_DEPS/lib shadowed it
# (0.4.4's first bundle shipped 15 chips' PopSIFT while the install had 21).
# scripts/sensordb.cmake: AliceVision 3.4.0 installs cameraSensors.db only when asked, and downloads it then; the file
# pins the sensordb commit.
cmake "$AV_DEV" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$AV_DEPS;$ROCM" \
  -DCMAKE_INSTALL_PREFIX="$AV_INSTALL" -DCMAKE_INSTALL_LIBDIR=lib \
  -DALICEVISION_BUNDLE_PREFIX="$AV_BUNDLE" \
  "-DALICEVISION_BUNDLE_SEARCH_LIBS_PATHS=$POPSIFT_INSTALL/lib;$AV_DEPS/lib;$ROCM/lib;$HIP_LLVM_LIB" \
  -DCMAKE_HIP_COMPILER="$HIP_CLANG" \
  -DCMAKE_HIP_ARCHITECTURES="$ARCHS" \
  -DALICEVISION_USE_CUDA=OFF -DALICEVISION_USE_HIP=ON -DALICEVISION_USE_SYCL=OFF \
  -DALICEVISION_USE_POPSIFT=$CHESHIRE_POPSIFT "-DPopSift_DIR=$POPSIFT_INSTALL/lib/cmake/PopSift" \
  -DALICEVISION_USE_CCTAG=OFF -DALICEVISION_USE_APRILTAG=OFF \
  -DALICEVISION_USE_OPENCV=OFF -DALICEVISION_USE_ONNX=OFF -DALICEVISION_USE_ONNX_GPU=OFF -DALICEVISION_USE_EMBREE=OFF \
  -DALICEVISION_USE_USD=$CHESHIRE_USD -DALICEVISION_USE_ALEMBIC=ON -DALICEVISION_BUILD_LIDAR=OFF \
  -DALICEVISION_BUILD_TESTS=OFF -DALICEVISION_BUILD_DOC=OFF -DALICEVISION_BUILD_SWIG_BINDING=OFF \
  -DMINIGLOG=ON -DTARGET_ARCHITECTURE=none -DUSE_SSE2=ON \
  -C "$ROOT/scripts/sensordb.cmake" \
  ${CHESHIRE_CMAKE_EXTRA:-}
# Assert the cache took the PopSift we named, not one it found. A cache configured earlier for
# the CUDA backend keeps PopSift_DIR=/opt/popsift-cuda, and find_package keeps it when the named
# directory is empty - the configure step never clears a cache. Checked after every configure so
# the failure surfaces here, not as "cannot resolve item 'libpopsift.so.0.10.0'" at bundle time
# seven minutes later (2026-09-20).
#
# The cache type varies and must not be matched: a value CMake took from -D is recorded as
# PopSift_DIR:UNINITIALIZED=, one find_package had to search for as PopSift_DIR:PATH=. Matching
# only :PATH= would fail every correct configure and pass the stale one.
if [ "$CHESHIRE_POPSIFT" = ON ]; then
  got=$(sed -n 's/^PopSift_DIR:[A-Z]*=//p' CMakeCache.txt)
  case "$got" in
    "$POPSIFT_INSTALL"/*) ;;
    *) echo "PopSift_DIR is '$got', not under $POPSIFT_INSTALL: a stale cache. Delete $AV_BUILD and reconfigure." >&2
       exit 1 ;;
  esac
fi
# The same for USD: the pxr AliceVision found must be the one in these deps.
if [ "$CHESHIRE_USD" = ON ]; then
  got=$(sed -n 's/^pxr_DIR:[A-Z]*=//p' CMakeCache.txt)
  [ "$got" = "$AV_DEPS" ] || { echo "pxr_DIR is '$got', not $AV_DEPS: delete $AV_BUILD and reconfigure." >&2; exit 1; }
fi
[ "$STEP" = configure ] && exit 0
cmake --build . --parallel "$JOBS"
[ "$STEP" = build ] && exit 0
cmake --install .
[ "$STEP" = install ] && exit 0
cmake --build . --target bundle
# WSL build boxes carry the WSL flavour of the HSA runtime (probes /dev/dxg, never /dev/kfd);
# a bundle made there fails hsa_init with OUT_OF_RESOURCES on a real Linux box. Replace it
# with the standard runtime from AMD's apt repo (hsa-rocr) when it looks like the WSL one. The size is the real file's
# (stat -L): libhsa-runtime64.so.1 is a symlink, 26 bytes, and the standard runtime names /dev/dxg too, so without -L
# every native bundle looked like WSL's (issue #9, Fedora, where apt-get is not there to replace it).
if grep -a -q "/dev/dxg" "$AV_BUNDLE/lib/libhsa-runtime64.so.1" && [ "$(stat -L -c %s "$AV_BUNDLE/lib/libhsa-runtime64.so.1")" -lt 3000000 ]; then
  echo "bundle has the WSL HSA runtime; swapping in hsa-rocr from the AMD apt repo"
  T=$(mktemp -d); ( cd "$T" && apt-get download hsa-rocr >/dev/null 2>&1 && dpkg-deb -x hsa-rocr_*.deb x )
  K=$(find "$T/x" -name "libhsa-runtime64.so.1.*" -type f | head -1)
  if [ -n "$K" ]; then
    rm -f "$AV_BUNDLE"/lib/libhsa-runtime64.so.1*
    cp "$K" "$AV_BUNDLE/lib/$(basename "$K")" && ln -sfn "$(basename "$K")" "$AV_BUNDLE/lib/libhsa-runtime64.so.1"
    echo "  -> $(basename "$K")"
  else
    echo "  WARNING: could not download hsa-rocr; bundle keeps the WSL runtime" >&2
  fi
  rm -rf "$T"
fi
# HIP dlopens the code-object manager at runtime; the bundler never sees it as a dependency, so
# it is placed here. Always from the resolved real file, always with cp -L, never trusting a name.
# The 2026-09-20 0.3.1 bundle shipped libamd_comgr.so.3.0.0 as a symlink to ITSELF: the alias line
# in the previous version of this block expanded to the full version and clobbered the copy it had
# just made, and the guard was `ls libamd_comgr.so.*`, which a dangling symlink satisfies. The
# bundle saw no GPU and its tarball was 56 MB short.
# A distribution's ROCm under /usr keeps it in lib64 (Fedora, issue #9); AMD's packages in /opt/rocm/lib.
C=""
for d in lib lib64; do
  C=$(readlink -f "$ROCM/$d/libamd_comgr.so.3" 2>/dev/null || true)
  [ -n "$C" ] && [ -f "$C" ] && break
done
if [ -n "$C" ] && [ -f "$C" ]; then
  rm -f "$AV_BUNDLE"/lib/libamd_comgr.so*
  cp -L "$C" "$AV_BUNDLE/lib/$(basename "$C")"
  ln -sfn "$(basename "$C")" "$AV_BUNDLE/lib/libamd_comgr.so.3"
  sz=$(stat -c %s "$AV_BUNDLE/lib/$(basename "$C")")
  [ "$sz" -gt 50000000 ] || { echo "libamd_comgr in the bundle is only $sz bytes" >&2; exit 1; }
  echo "added $(basename "$C") to the bundle ($((sz / 1048576)) MB, real file)"
else
  echo "no libamd_comgr under $ROCM/lib or $ROCM/lib64 - HIP would find no GPU; not bundling" >&2
  exit 1
fi
# USD finds its plugins (file formats, schemas, the asset resolver) from usd/plugInfo.json beside its own libraries, and
# loads a plugin's library only when a stage needs it, so the bundler, which follows links, misses both. AliceVision's
# MakeBundle copied the folder on Windows only before 3.4.0 (#2256 copies it into lib on Linux too) and still misses the
# plugin libraries. Here: the folder into lib/usd (again, harmlessly, on 3.4.0), and every libusd_* it names, as the
# deps install them.
if [ "$CHESHIRE_USD" = ON ]; then
  [ -f "$AV_DEPS/lib/usd/plugInfo.json" ] || { echo "no $AV_DEPS/lib/usd/plugInfo.json: USD's plugins cannot be bundled" >&2; exit 1; }
  rm -rf "$AV_BUNDLE/lib/usd" && cp -a "$AV_DEPS/lib/usd" "$AV_BUNDLE/lib/usd"
  n=0
  for f in "$AV_DEPS"/lib/libusd_*.so*; do
    [ -e "$AV_BUNDLE/lib/$(basename "$f")" ] || { cp -a "$f" "$AV_BUNDLE/lib/"; n=$((n + 1)); }
  done
  echo "added USD's plugin folder ($(find "$AV_BUNDLE/lib/usd" -name plugInfo.json | wc -l) plugInfo.json) and $n libusd files the bundler had not taken"
fi
# RUNPATHs, last, once nothing else is copied in: through 0.4.7 nothing in the bundle ran without LD_LIBRARY_PATH.
bash "$ROOT/scripts/linux/bundle-runpath.sh" "$AV_BUNDLE"
echo "BUNDLE -> $AV_BUNDLE"
