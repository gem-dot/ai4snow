#!/bin/zsh
set -eu
: ${A4WORK:=/tmp/ai4snow-1788/master}
: ${MOV:=$HOME/Downloads/IMG_1788.MOV}
: ${FF:=$HOME/miniconda3/envs/snowboard/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-aarch64-v9.0}
mkdir -p "$A4WORK"
for range in '4.0 3.3 200' '13.0 5.6 650'; do
 read at length idx <<<"$range"
 "$FF" -v error -hwaccel videotoolbox -ss "$at" -i "$MOV" -t "$length" -an -vf "fps=50,zscale=w=1440:h=2560:t=linear:npl=970,format=gbrpf32le,zscale=p=709,tonemap=tonemap=mobius:param=0.4:desat=0.2:peak=1.2,zscale=t=709:m=709:r=full,format=yuvj444p,eq=gamma=1.1:gamma_b=1.16:gamma_r=0.96:brightness=0.013,unsharp=5:5:0.55" -q:v 2 -start_number "$idx" -y "$A4WORK/%d.jpg"
done
