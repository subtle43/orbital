"""Build the final planet textures from the downloaded sources.
Run after downloading the raw maps:  python make_assets.py

Produces:
  assets/earth_surface.jpg  - high-res Blue Marble day map with clouds baked in
  assets/moon_surface.jpg   - LRO colour Moon map (converted from TIFF)
"""
import os
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # allow large NASA images


def first_existing(*names):
    for n in names:
        if os.path.exists(n):
            return n
    return None


# ---- Earth: day map + baked clouds ---------------------------------------
day_src = first_existing("assets/earth_day_hi.jpg", "assets/earth_day.jpg")
day = Image.open(day_src).convert("RGB")
print("earth base:", day_src, day.size)

cloud_src = first_existing("assets/earth_clouds_8k.jpg", "assets/earth_clouds.png")
if cloud_src:
    clouds = Image.open(cloud_src).convert("L").resize(day.size, Image.LANCZOS)
    mask = clouds.point(lambda v: int(v * 0.7))          # subtle, keep surface crisp
    white = Image.new("RGB", day.size, (245, 248, 252))
    day = Image.composite(white, day, mask)
    print("baked clouds from", cloud_src)

day.save("assets/earth_surface.jpg", quality=92)
print("wrote assets/earth_surface.jpg", day.size)

# ---- Moon: convert TIFF (or fall back to existing jpg) -------------------
moon_src = first_existing("assets/moon_4k.tif", "assets/moon_hi.jpg", "assets/moon.jpg")
moon = Image.open(moon_src).convert("RGB")
moon.save("assets/moon_surface.jpg", quality=92)
print("wrote assets/moon_surface.jpg from", moon_src, moon.size)
