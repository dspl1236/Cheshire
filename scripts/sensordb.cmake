# The camera sensor database (cameraSensors.db) that CameraInit reads to turn a focal length in millimetres into
# pixels. Loaded by every AliceVision build script with `cmake -C`.
#
# AliceVision 3.4.0 moved the database out of its source tree into https://github.com/alicevision/sensordb
# (alicevision/AliceVision#2269) and installs it into share/aliceVision only with ALICEVISION_INSTALL_SENSORDB=ON,
# which downloads it at build time. That option is off by default, and upstream's URL is the head of sensordb's
# develop branch, so two builds a month apart can ship different files. Cheshire turns the option on and pins one
# sensordb commit, so a package is reproducible.
#
# Inside Meshroom this file is not read: Meshroom passes CameraInit its own copy (ALICEVISION_SENSOR_DB), and CameraInit
# is not a paired node. It is read when the package runs on its own, or as the AliceVision of a Meshroom run from
# source. Without it, a photo whose EXIF has no 35 mm equivalent focal length starts from an assumed 36 mm sensor.
#
# To take newer cameras: change the commit and CHESHIRE_SENSORDB_SHA256 together. The package scripts
# (package_windows.py, windows/package-cuda.ps1, linux/wsl-pack-bundle.sh, linux/package-cuda.sh) refuse a package
# whose cameraSensors.db is missing or has another hash.
#
# 6251bc2 (2026-11-22) is the database AliceVision's tree held last (blob 081d3b7, as of b4f4d28^), byte for byte the
# copy Meshroom 2026.1.0 ships.

set(ALICEVISION_INSTALL_SENSORDB ON CACHE BOOL "Download the camera sensor database and install it into share/aliceVision" FORCE)
set(ALICEVISION_SENSORDB_URL
    "https://raw.githubusercontent.com/alicevision/sensordb/6251bc28ddf41ecc775edc4d4229ee44dd5c5e7a/cameraSensors.db"
    CACHE STRING "URL of the camera sensor database (cameraSensors.db) to download" FORCE)
set(CHESHIRE_SENSORDB_SHA256 "1e11f9f6eb290c8b039d5e0ee49f8e12ae0d05911f822d0c4aa1fdc66ada9650")
