#!/usr/bin/env bash
# Cheshire Linux: build AliceVision's third-party dependencies with its own superbuild
# (ALICEVISION_BUILD_DEPENDENCIES=ON), CUDA-free. Tested in WSL2 Ubuntu 24.04 with ROCm 7.2; on Fedora 45 (GCC 16) by a
# user (issue #9), whose fixes for GCC 15/16 are below.
# Usage: scripts/linux/build-deps.sh [install-prefix] [build-dir]
#
# The four switches pinned OFF below (SuiteSparse, LAPACK, Xerces-C, OpenMP) are what the noble deps that every Linux
# release through 0.4.4 shipped were configured with, read back from their CMakeCache (2026-10-10); the superbuild's
# defaults turn the first two ON on Linux. SuiteSparse off keeps GPL CHOLMOD out of the bundles, and the bundles' Ceres
# has always been CERES_NO_SUITESPARSE; pinning them makes a fresh superbuild (the jammy container) configure the same.
# Embree and libwebp (both new, default ON, in AliceVision 3.4.0's superbuild) are pinned off as well: no AliceVision
# program uses Embree, and OpenImageIO has always been built here without WebP.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
AV_DEV="$ROOT/third_party/aliceVision"
AV_INSTALL="${1:-/opt/AliceVision_deps}"
AV_BUILD="${2:-$HOME/av-deps-build}"
JOBS="${JOBS:-$(nproc)}"
# CMake 4 refuses projects declaring cmake_minimum_required < 3.5 (lz4, OpenMesh); this is
# honoured by every nested configure the superbuild runs.
export CMAKE_POLICY_VERSION_MINIMUM=3.5
# GCC 13: assimp's bundled Draco lacks <cstdint> includes ("uint8_t was not declared")
ASSIMP_CMAKE="$AV_DEV/src/cmake/deps/assimp.cmake"
grep -q "include cstdint" "$ASSIMP_CMAKE" || sed -i 's|            -DASSIMP_BUILD_DRACO:BOOL=ON|            -DASSIMP_BUILD_DRACO:BOOL=ON\n            "-DCMAKE_CXX_FLAGS=-include cstdint"|' "$ASSIMP_CMAKE"
# Ceres without CUDA, as every shipped Linux Ceres (CERES_NO_CUDA): the noble deps were built before the box had a CUDA
# toolkit, so Ceres found none. Where one is installed (the jammy container), Ceres 2.2's USE_CUDA defaults ON, and its
# configure failed there identifying nvcc (2026-10-10).
# AliceVision 3.4.0's superbuild takes Ceres 2.3, whose options are WITH_*, and passes WITH_CUDA=OFF itself.
CERES_CMAKE="$AV_DEV/src/cmake/deps/ceres.cmake"
if ! grep -q "WITH_CUDA=OFF" "$CERES_CMAKE"; then
  grep -q "USE_CUDA" "$CERES_CMAKE" || sed -i 's|            -DMINIGLOG=ON|            -DMINIGLOG=ON\n            -DUSE_CUDA:BOOL=OFF|' "$CERES_CMAKE"
  grep -q "USE_CUDA:BOOL=OFF" "$CERES_CMAKE" || { echo "could not pin Ceres' CUDA off in $CERES_CMAKE" >&2; exit 1; }
fi
# ...and without SuiteSparse or LAPACK, as every shipped Linux Ceres (CERES_NO_SUITESPARSE, CERES_NO_LAPACK; sparse
# solves through Eigen). AV_BUILD_SUITESPARSE/LAPACK=OFF below only stop the superbuild building its own; ceres.cmake
# still asks Ceres for both, so Ceres took the system's wherever their devel packages were installed. On Fedora that
# put FlexiBLAS in the bundle, which cannot find its backends from there, and every node aborted at startup (issue #9).
# (Ceres 2.2's SUITESPARSE/LAPACK, Ceres 2.3's WITH_SUITESPARSE/WITH_LAPACK)
sed -i 's|-D\(WITH_\)\?SUITESPARSE:BOOL=$<IF:$<PLATFORM_ID:Darwin>,OFF,ON>|-D\1SUITESPARSE:BOOL=OFF|; s|-D\(WITH_\)\?LAPACK:BOOL=ON|-D\1LAPACK:BOOL=OFF|' "$CERES_CMAKE"
grep -q "SUITESPARSE:BOOL=OFF" "$CERES_CMAKE" && grep -q "LAPACK:BOOL=OFF" "$CERES_CMAKE" || { echo "could not pin SuiteSparse and LAPACK off in $CERES_CMAKE" >&2; exit 1; }
# zlib from its GitHub release: zlib.net serves only the latest release at its top level and moved 1.3.2 away, so the
# superbuild's URL answers 404 (issue #9, 2026-12-12). The same tarball (the hash is unchanged); upstream made the same
# change in alicevision/AliceVision#2262.
VERSIONS_CMAKE="$AV_DEV/src/cmake/DependenciesVersions.cmake"
sed -i 's|"https://www.zlib.net/zlib-${DEP_ZLIB_VERSION}.tar.gz"|"https://github.com/madler/zlib/releases/download/v${DEP_ZLIB_VERSION}/zlib-${DEP_ZLIB_VERSION}.tar.gz"|' "$VERSIONS_CMAKE"
grep -q "github.com/madler/zlib" "$VERSIONS_CMAKE" || { echo "could not point zlib at GitHub in $VERSIONS_CMAKE" >&2; exit 1; }
# GCC 16: the yaml-cpp that OpenColorIO builds for itself lacks <cstdint> in emitterutils.cpp, as assimp's Draco does
# above. OCIO's Installyaml-cpp.cmake starts yaml-cpp's CXX flags from yaml-cpp_CXX_FLAGS, which it never sets (issue #9)
OCIO_CMAKE="$AV_DEV/src/cmake/deps/opencolorio.cmake"
grep -q "yaml-cpp_CXX_FLAGS" "$OCIO_CMAKE" || sed -i 's|            -DCMAKE_CXX_STANDARD=17|            -DCMAKE_CXX_STANDARD=17\n            "-Dyaml-cpp_CXX_FLAGS=-include cstdint"|' "$OCIO_CMAKE"
grep -q "yaml-cpp_CXX_FLAGS" "$OCIO_CMAKE" || { echo "could not add <cstdint> to OpenColorIO's yaml-cpp in $OCIO_CMAKE" >&2; exit 1; }
# GCC 15 and later default to C23, where geogram's bundled triangle.c declares `void trifree();` as a function of no
# arguments and then calls it with one; C17 as GCC 14 and earlier compiled it (issue #9)
GEOGRAM_CMAKE="$AV_DEV/src/cmake/deps/geogram.cmake"
grep -q "std=gnu17" "$GEOGRAM_CMAKE" || sed -i 's|            -DGEOGRAM_WITH_LUA=OFF|            -DGEOGRAM_WITH_LUA=OFF\n            -DCMAKE_C_FLAGS=-std=gnu17|' "$GEOGRAM_CMAKE"
grep -q "std=gnu17" "$GEOGRAM_CMAKE" || { echo "could not pin C17 for geogram in $GEOGRAM_CMAKE" >&2; exit 1; }
# USD (after 0.4.7): Meshroom 2026.1's node descriptions pass the SfM between nodes as .usda files, so a build without it
# stops at the first SfM node there ("AliceVision is built without USD support"). The superbuild builds USD (25.08)
# against its own TBB and OpenSubdiv, both of which it already built. CHESHIRE_USD=OFF builds the deps as through 0.4.7.
# ...but neither usd.cmake nor opensubdiv.cmake passes TBB_CMAKE_FLAGS (OpenCV, CCTag and AliceVision itself do), and
# CMake searches /usr before the install prefix, so where the system has a TBB (Ubuntu's libtbb-dev, 2021.11) both took
# its config and headers, while OpenSubdiv's include path gave part of USD the superbuild's 2022.1. USD puts TBB types in
# exported signatures, so libusd_usdImaging (2022.1 headers) wanted a ComputeBoundMaterial that libusd_usdShade (2021.11)
# did not export, and AliceVision's link of aliceVision_exportMeshUSD failed (2026-12-16).
USD_CMAKE="$AV_DEV/src/cmake/deps/usd.cmake"
grep -q "TBB_CMAKE_FLAGS" "$USD_CMAKE" || sed -i 's|            -DPXR_BUILD_GPU_SUPPORT=OFF|            -DPXR_BUILD_GPU_SUPPORT=OFF\n            ${TBB_CMAKE_FLAGS}|' "$USD_CMAKE"
grep -q "TBB_CMAKE_FLAGS" "$USD_CMAKE" || { echo "could not point USD at the superbuild's TBB in $USD_CMAKE" >&2; exit 1; }
OSD_CMAKE="$AV_DEV/src/cmake/deps/opensubdiv.cmake"
grep -q "TBB_CMAKE_FLAGS" "$OSD_CMAKE" || sed -i 's|            -DNO_TBB=OFF|            -DNO_TBB=OFF\n            ${TBB_CMAKE_FLAGS}|' "$OSD_CMAKE"
grep -q "TBB_CMAKE_FLAGS" "$OSD_CMAKE" || { echo "could not point OpenSubdiv at the superbuild's TBB in $OSD_CMAKE" >&2; exit 1; }
mkdir -p "$AV_BUILD" "$AV_INSTALL/lib"
ln -sfn lib "$AV_INSTALL/lib64"
cd "$AV_BUILD"
cmake "$AV_DEV" \
  -DCMAKE_BUILD_TYPE=Release \
  -DALICEVISION_BUILD_DEPENDENCIES:BOOL=ON \
  -DAV_BUILD_ALICEVISION:BOOL=OFF \
  -DCMAKE_INSTALL_PREFIX="$AV_INSTALL" \
  -DAV_BUILD_ZLIB:BOOL=ON \
  -DAV_BUILD_CUDA:BOOL=OFF \
  -DAV_BUILD_POPSIFT:BOOL=OFF \
  -DAV_BUILD_CCTAG:BOOL=OFF \
  -DAV_BUILD_APRILTAG:BOOL=OFF \
  -DAV_BUILD_USD:BOOL="${CHESHIRE_USD:-ON}" \
  -DAV_BUILD_PCL:BOOL=OFF \
  -DAV_BUILD_E57FORMAT:BOOL=OFF \
  -DAV_BUILD_OPENCV:BOOL=OFF \
  -DAV_BUILD_ONNXRUNTIME:BOOL=OFF \
  -DAV_BUILD_FFMPEG:BOOL=OFF \
  -DAV_BUILD_VPX:BOOL=OFF \
  -DAV_BUILD_PYBIND11:BOOL=ON \
  -DAV_BUILD_SWIG:BOOL=OFF \
  -DAV_BUILD_SUITESPARSE:BOOL=OFF \
  -DAV_BUILD_LAPACK:BOOL=OFF \
  -DAV_BUILD_XERCESC:BOOL=OFF \
  -DAV_BUILD_OPENMP:BOOL=OFF \
  -DAV_BUILD_EMBREE:BOOL=OFF \
  -DAV_BUILD_WEBP:BOOL=OFF \
  -DPython_EXECUTABLE="$(command -v python3)"
cmake --build . --parallel "$JOBS"
# the superbuild drops dependency tools into bin/; keep them out of the AliceVision bin
if [ -d "$AV_INSTALL/bin" ] && [ ! -d "$AV_INSTALL/bin-deps" ]; then mv "$AV_INSTALL/bin" "$AV_INSTALL/bin-deps"; fi
echo "DEPS OK -> $AV_INSTALL"
