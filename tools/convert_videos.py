"""Re-encode clips to H.264 .mp4 so OpenCV can read them, and map FASH file names to the names in labels.csv.

Usage: python tools/convert_videos.py IN_DIR OUT_DIR [--fash]
  --fash   name outputs fash_S<k>.mp4, taking S<k> from names such as 2036-7902-4-21-S5.mpg or fash_S5.ogv
Accepted inputs: .mpg .mpeg .ogv .webm .avi .mov .mp4. Uses the ffmpeg binary shipped with imageio-ffmpeg.
Prints the SHA-256 of each input and output.
"""
import argparse
import hashlib
import os
import re
import subprocess

import imageio_ffmpeg

EXT = ('.mpg', '.mpeg', '.ogv', '.webm', '.avi', '.mov', '.mp4')


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


ap = argparse.ArgumentParser()
ap.add_argument('src')
ap.add_argument('dst')
ap.add_argument('--fash', action='store_true')
a = ap.parse_args()
os.makedirs(a.dst, exist_ok=True)
ff = imageio_ffmpeg.get_ffmpeg_exe()
for f in sorted(os.listdir(a.src)):
    if not f.lower().endswith(EXT):
        continue
    stem = os.path.splitext(f)[0]
    if a.fash:
        m = re.search(r'S(\d+)$', stem)
        if not m:
            print('skip (no S<k> in name):', f)
            continue
        stem = f'fash_S{m.group(1)}'
    src, out = os.path.join(a.src, f), os.path.join(a.dst, stem + '.mp4')
    subprocess.run([ff, '-y', '-loglevel', 'error', '-i', src, '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', out],
                   check=True)
    print(f'{sha(src)}  {f}\n{sha(out)}  {os.path.basename(out)}')
