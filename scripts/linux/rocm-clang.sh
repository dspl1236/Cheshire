# Sourced by build-alicevision.sh and build-popsift.sh, with ROCM set: finds ROCm's clang++ (HIP_CLANG) and the LLVM
# lib directory beside it (HIP_LLVM_LIB). AMD's packages put it in $ROCM/lib/llvm (/opt/rocm/lib/llvm); Fedora's
# rocm-clang puts it in /usr/lib64/rocm/llvm, with the rest of ROCm in /usr (issue #9). With ROCM=/usr that compiler is
# all Fedora needs: CMake's HIP language takes /usr as the ROCm root and find_package(hip) finds /usr/lib64/cmake/hip.
HIP_CLANG=""
for c in "$ROCM/lib/llvm/bin/clang++" "$ROCM/lib64/rocm/llvm/bin/clang++"; do
  if [ -x "$c" ]; then HIP_CLANG="$c"; break; fi
done
if [ -z "$HIP_CLANG" ]; then
  echo "no ROCm clang++ under $ROCM/lib/llvm/bin or $ROCM/lib64/rocm/llvm/bin: set ROCM_PATH (Fedora: ROCM_PATH=/usr, dnf install rocm-clang)" >&2
  exit 1
fi
HIP_LLVM_LIB="${HIP_CLANG%/bin/clang++}/lib"
