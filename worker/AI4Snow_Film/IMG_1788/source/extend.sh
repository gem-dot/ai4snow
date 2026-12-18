#!/bin/zsh
set -eu
cd "${0:A:h}"
export A4WORK="${A4WORK:-/tmp/ai4snow-1788/master}"
export FF="${FF:-$HOME/miniconda3/envs/snowboard/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-aarch64-v9.0}"
for version in main review; do
  if [[ $version = main ]]; then name=AI4Snow_1788; else name=IMG_1788_Coach; fi
  CUT=$version node tail.mjs > "$A4WORK/$version-tail.log" 2>&1
  printf "file '%s'\nfile '%s'\n" "$PWD/../$name.mp4" "$A4WORK/tail_$version.mp4" > "$A4WORK/$version.ffconcat"
  "$FF" -v warning -f concat -safe 0 -i "$A4WORK/$version.ffconcat" -map 0:v:0 -an -c copy -movflags +faststart -y "../${name}_Plus3s.mp4"
done
