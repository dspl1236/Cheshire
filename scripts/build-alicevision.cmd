@echo off
rem Full AliceVision build with the HIP depth-map backend (Windows, clang-cl, prebuilt vcpkg deps).
rem Usage: scripts\build-alicevision.cmd [gfxArch] [configure|build|install]   (default: gfx1201 build)
setlocal
call "%~dp0env.cmd" || exit /b 1
set ARCH=%~1
if "%ARCH%"=="" set ARCH=gfx1201
set STEP=%~2
if "%STEP%"=="" set STEP=build
rem CHESHIRE_HIP_ARCHS: semicolon list of code objects to build (cmd splits ";" in arguments, so it
rem cannot be passed as %1); ARCH then only names the build directory.
set ARCHS=%ARCH%
if defined CHESHIRE_HIP_ARCHS set ARCHS=%CHESHIRE_HIP_ARCHS%
set R=%CHESHIRE_ROOT:\=/%
rem GPU SIFT: a HIP popsift build (see hip/port/popsift). CHESHIRE_POPSIFT=ON|OFF decides; unset, it is
rem ON when a PopSift install is at CHESHIRE_POPSIFT_DIR and OFF with a warning otherwise. It used to
rem default to OFF, the trap that shipped a CPU-SIFT CUDA zip in v0.3.2 (docs/04): a build that forgot
rem the variable had no GPU SIFT and nothing said so. package_windows.py now refuses such a package.
if not defined CHESHIRE_POPSIFT_DIR set CHESHIRE_POPSIFT_DIR=%R%/build/popsift-install/lib/cmake/PopSift
if not defined CHESHIRE_POPSIFT (
  if exist "%CHESHIRE_POPSIFT_DIR:/=\%\PopSiftConfig.cmake" (
    set CHESHIRE_POPSIFT=ON
    echo GPU SIFT: PopSift found at %CHESHIRE_POPSIFT_DIR%, CHESHIRE_POPSIFT=ON
  ) else (
    set CHESHIRE_POPSIFT=OFF
    echo WARNING: no PopSift at %CHESHIRE_POPSIFT_DIR%: building WITHOUT GPU SIFT ^(set CHESHIRE_POPSIFT_DIR, or CHESHIRE_POPSIFT=OFF to silence this^)
  )
)
set LLVMBIN=%ROCM_PATH%/lib/llvm/bin
if defined CHESHIRE_LLVM_BIN set LLVMBIN=%CHESHIRE_LLVM_BIN%
set V=%R%/tools/vcpkg-deps/x64-windows-release
rem CHESHIRE_BUILD_SUFFIX: keep variants side by side (e.g. -emu for the mipmap-emulation build)
set BLD=%R%/build/av-%ARCH%%CHESHIRE_BUILD_SUFFIX%
set INST=%R%/build/av-%ARCH%%CHESHIRE_BUILD_SUFFIX%-install
rem CHESHIRE_MIPMAP_NATIVE=0: emulated mip levels (array or linear storage, CHESHIRE_MIPMAP_STORAGE at run time)
set MIPFLAG=-DCHESHIRE_NATIVE_MIPMAP
if "%CHESHIRE_MIPMAP_NATIVE%"=="0" set MIPFLAG=

python "%R%/scripts/apply_hip_patch.py" || exit /b 1

rem OpenMP 3+ omp.h shim (see hip/compat/include/omp_shim). Via the environment so CMake's
rem own MSVC defaults (/EHsc /DWIN32 ...) stay intact; -DCMAKE_CXX_FLAGS would replace them.
rem /arch:AVX2: AliceVision's OptimizeForArchitecture (TARGET_ARCHITECTURE=core) emits /arch:SSE2 (ignored by
rem clang-cl on x64) while defining __SSE3__ etc., so Eigen picks SSE3 intrinsics the compiler will not inline.
rem CHESHIRE_ARCH_FLAG: /arch:AVX2 (default; Haswell 2013 and newer) or /arch:AVX for older CPUs
set ARCHFLAG=%CHESHIRE_ARCH_FLAG%
if "%ARCHFLAG%"=="" set ARCHFLAG=/arch:AVX2
rem CHESHIRE_EXTRA_CXXFLAGS: appended to the host compiler flags (e.g. a /FI shim for an older clang)
set CFLAGS=-I%R%/hip/compat/include/omp_shim %ARCHFLAG% %CHESHIRE_EXTRA_CXXFLAGS%
set CXXFLAGS=-I%R%/hip/compat/include/omp_shim %ARCHFLAG% %CHESHIRE_EXTRA_CXXFLAGS%

rem STL helper shim: the vcpkg archive was built with a newer MSVC STL that exports
rem __std_min/max_element_*i from msvcp140; MSVC 14.50.35717 does not. See hip/compat/stlcompat.
set STLC=%R%/build/stlcompat
if not exist "%STLC%" mkdir "%STLC%"
"%LLVMBIN%/clang-cl.exe" /nologo /O2 /MD /c "%R%/hip/compat/stlcompat/std_minmax_element.cpp" /Fo"%STLC%/std_minmax_element.obj" || exit /b 1
rem HIP SDK 6.2 ships no llvm-lib; any archiver works for one object, use the 7.2.1 wheel one
set LLVMLIB=%LLVMBIN%/llvm-lib.exe
if not exist "%LLVMLIB%" set LLVMLIB=%R%/tools/venv-rocm/Lib/site-packages/_rocm_sdk_devel/lib/llvm/bin/llvm-lib.exe
"%LLVMLIB%" /nologo /out:"%STLC%/stlcompat.lib" "%STLC%/std_minmax_element.obj" || exit /b 1

rem OpenMP from the active toolset at every configure: the cache otherwise keeps the folder of the toolset it was
rem first configured with, and a Build Tools update that removes that folder breaks the link (2026-11-28).
rem AliceVision 3.4.0 (0370b81) also looks for LLVM's own libomp.lib (vcpkg port llvm-openmp) and, finding none in
rem these deps, warns that it links the toolset's runtime: expected. package_windows.py ships LLVM's build of that
rem runtime under the toolset's name (third_party/llvm-openmp), so the package redistributes nothing it may not.
rem scripts/sensordb.cmake: AliceVision 3.4.0 installs cameraSensors.db only when asked, and downloads it then; the
rem file pins the sensordb commit.
cmake -S "%R%/third_party/aliceVision" -B "%BLD%" -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  "-DCMAKE_EXE_LINKER_FLAGS=%STLC%/stlcompat.lib" ^
  "-DOpenMP_libomp_LIBRARY=%VCToolsInstallDir:\=/%lib/x64/libomp.lib" ^
  "-DCMAKE_SHARED_LINKER_FLAGS=%STLC%/stlcompat.lib" ^
  "-DCMAKE_C_COMPILER=%LLVMBIN%/clang-cl.exe" ^
  "-DCMAKE_CXX_COMPILER=%LLVMBIN%/clang-cl.exe" ^
  "-DCMAKE_HIP_COMPILER=%LLVMBIN%/clang-cl.exe" ^
  "-DCMAKE_HIP_ARCHITECTURES=%ARCHS%" ^
  "-DCMAKE_HIP_FLAGS=--rocm-path=%ROCM_PATH% --rocm-device-lib-path=%HIP_DEVICE_LIB_PATH% %MIPFLAG% %CHESHIRE_HIP_EXTRA_FLAGS%" ^
  "-DCMAKE_PREFIX_PATH=%ROCM_PATH%" ^
  "-DCMAKE_TOOLCHAIN_FILE=%V%/scripts/buildsystems/vcpkg.cmake" ^
  -DVCPKG_TARGET_TRIPLET=x64-windows-release -DVCPKG_MANIFEST_MODE=OFF ^
  "-DCMAKE_INSTALL_PREFIX=%INST%" ^
  -DBUILD_SHARED_LIBS=ON -DTARGET_ARCHITECTURE=none ^
  -DALICEVISION_USE_CUDA=OFF -DALICEVISION_USE_HIP=ON -DALICEVISION_USE_SYCL=OFF ^
  -DALICEVISION_USE_POPSIFT=%CHESHIRE_POPSIFT% "-DPopSift_DIR=%CHESHIRE_POPSIFT_DIR%" -DALICEVISION_USE_ONNX_GPU=OFF -DALICEVISION_USE_CCTAG=OFF ^
  -DALICEVISION_USE_OPENCV=OFF -DALICEVISION_USE_APRILTAG=OFF -DALICEVISION_BUILD_TESTS=OFF ^
  -DALICEVISION_BUILD_DOC=OFF -DALICEVISION_USE_EMBREE=OFF ^
  -DLEMON_LIBRARY=LEMON::lemon ^
  -C "%R%/scripts/sensordb.cmake" ^
  %CHESHIRE_CMAKE_EXTRA% ^
  || exit /b 1
if "%STEP%"=="configure" exit /b 0
cmake --build "%BLD%" %CHESHIRE_BUILD_VERBOSE% -- -k 0 || exit /b 1
if "%STEP%"=="build" exit /b 0
cmake --install "%BLD%" || exit /b 1
