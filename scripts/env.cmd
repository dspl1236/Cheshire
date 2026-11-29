@echo off
rem Cheshire build environment (Windows, native HIP via ROCm 7.2.1 pip wheels).
rem Usage: call scripts\env.cmd   (from the repo root or anywhere)
set CHESHIRE_ROOT=%~dp0..
for %%I in ("%CHESHIRE_ROOT%") do set CHESHIRE_ROOT=%%~fI
set CHESHIRE_TOOLS=%CHESHIRE_ROOT%\tools

rem ROCm root = the rocm_sdk_devel package inside the pip venv (forward slashes: CMake chokes on backslashes in env vars)
set ROCM_PATH=%CHESHIRE_TOOLS%/venv-rocm/Lib/site-packages/_rocm_sdk_devel
rem CHESHIRE_ROCM_PATH: another toolchain root, e.g. a copied HIP SDK 6.2 tree (tools/rocm-6.2) for the
rem HIP 6 runtime that AMD ships with the Windows driver and that still enumerates RDNA2 cards.
if defined CHESHIRE_ROCM_PATH set ROCM_PATH=%CHESHIRE_ROCM_PATH%
set ROCM_PATH=%ROCM_PATH:\=/%
set HIP_PATH=%ROCM_PATH%
set HIP_PLATFORM=amd
set HIP_DEVICE_LIB_PATH=%ROCM_PATH%/lib/llvm/amdgcn/bitcode
if defined CHESHIRE_DEVICE_LIB_PATH set HIP_DEVICE_LIB_PATH=%CHESHIRE_DEVICE_LIB_PATH%
set CHESHIRE_HIP_CLANG=%ROCM_PATH%/lib/llvm/bin/clang++.exe

rem MSVC 2026 Build Tools host compiler (vcvarsall prints a harmless vswhere warning), pinned to the 14.50 toolset.
rem 14.52's <cmath> adds constexpr isgreater/isless/... overloads under __clang__; clang in HIP mode takes constexpr
rem functions as __host__ __device__, so they clash with its own device overloads and every HIP file fails to compile
rem (found 2026-11-28, after a Build Tools update replaced 14.50.35717, which built v0.4.6). Install "MSVC v14.50"
rem beside the newer one in the Visual Studio Installer (Individual components). CHESHIRE_MSVC_VER picks another
rem toolset; CHESHIRE_MSVC_VER=latest takes the newest installed.
if not defined CHESHIRE_MSVC_VER set CHESHIRE_MSVC_VER=14.50
set CHESHIRE_VCVARS_ARG=-vcvars_ver=%CHESHIRE_MSVC_VER%
if "%CHESHIRE_MSVC_VER%"=="latest" set CHESHIRE_VCVARS_ARG=
if not defined VCToolsInstallDir call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64 %CHESHIRE_VCVARS_ARG% >nul
if not defined VCToolsInstallDir (
  echo [cheshire] no MSVC toolset %CHESHIRE_MSVC_VER%: add "MSVC v%CHESHIRE_MSVC_VER%" build tools in the Visual Studio Installer, or set CHESHIRE_MSVC_VER
  exit /b 1
)
for /f "delims=" %%I in ('dir /b /s "%VCToolsInstallDir%bin\Hostx64\x64\cl.exe"') do set CHESHIRE_CL=%%I
set CHESHIRE_CL=%CHESHIRE_CL:\=/%

set PATH=%CHESHIRE_TOOLS%\cmake\bin;%CHESHIRE_TOOLS%\ninja;%CHESHIRE_TOOLS%\venv-rocm\Lib\site-packages\_rocm_sdk_devel\bin;%PATH%
echo [cheshire] ROCM_PATH=%ROCM_PATH%
echo [cheshire] CL=%CHESHIRE_CL%
exit /b 0
