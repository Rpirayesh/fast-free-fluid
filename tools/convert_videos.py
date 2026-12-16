"""Re-encode clips (for example the FASH .ogv files) to H.264 .mp4 so OpenCV can read them.

Usage: python tools/convert_videos.py IN_DIR OUT_DIR [--prefix fash_]
Uses the ffmpeg binary shipped with imageio-ffmpeg.
"""
import argparse
import os
import subprocess

import imageio_ffmpeg

ap = argparse.ArgumentParser()
ap.add_argument('src')
ap.add_argument('dst')
ap.add_argument('--prefix', default='')
a = ap.parse_args()
os.makedirs(a.dst, exist_ok=True)
ff = imageio_ffmpeg.get_ffmpeg_exe()
for f in sorted(os.listdir(a.src)):
    if not f.lower().endswith(('.ogv', '.webm', '.avi', '.mov', '.mp4')):
        continue
    out = os.path.join(a.dst, a.prefix + os.path.splitext(f)[0].removeprefix(a.prefix) + '.mp4')
    subprocess.run([ff, '-y', '-loglevel', 'error', '-i', os.path.join(a.src, f), '-an', '-c:v', 'libx264',
                    '-pix_fmt', 'yuv420p', out], check=True)
    print(out)
