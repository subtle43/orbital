"""Build the game's textures, FX sprites and sounds from the raw sources.
Run after downloading the raw maps:  python make_assets.py

Produces:
  assets/earth_surface.jpg  - high-res Blue Marble day map with clouds baked in
  assets/earth_night.jpg    - NASA night-lights map (for the day/night shader)
  assets/earth_spec.jpg     - ocean specular mask derived from the day map
  assets/moon_surface.jpg   - LRO colour Moon map (converted from TIFF)
  assets/fx/glow.png        - radial glow sprite (sun, engine glow)
  assets/fx/milkyway.jpg    - procedural milky-way band for the sky sphere
  assets/sounds/*.wav       - procedural engine rumble / staging / UI sounds
"""
import math
import os
import random
import struct
import wave

from PIL import Image, ImageDraw, ImageFilter

Image.MAX_IMAGE_PIXELS = None  # allow large NASA images
random.seed(7)

os.makedirs("assets/fx", exist_ok=True)
os.makedirs("assets/sounds", exist_ok=True)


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
    day_clouded = Image.composite(white, day, mask)
    print("baked clouds from", cloud_src)
else:
    day_clouded = day

day_clouded.save("assets/earth_surface.jpg", quality=92)
print("wrote assets/earth_surface.jpg", day_clouded.size)

# ---- Earth: night lights ---------------------------------------------------
night_src = first_existing("assets/earth_lights_raw.jpg")
if night_src:
    night = Image.open(night_src).convert("RGB")
    # warm the lights slightly and kill any blue haze in the source
    r, g, b = night.split()
    night = Image.merge("RGB", (r.point(lambda v: min(255, int(v * 1.15))),
                                g.point(lambda v: int(v * 0.92)),
                                b.point(lambda v: int(v * 0.55))))
    night.save("assets/earth_night.jpg", quality=90)
    print("wrote assets/earth_night.jpg", night.size)

# ---- Earth: ocean specular mask (water = bright, land/cloud = dark) --------
small = day.resize((2048, 1024), Image.LANCZOS)  # from the CLOUDLESS day map
px = small.load()
spec = Image.new("L", small.size, 0)
sp = spec.load()
for y in range(small.size[1]):
    for x in range(small.size[0]):
        r, g, b = px[x, y]
        # ocean: blue-dominant and dark-ish; polar ice stays dark
        if b > r + 8 and b > g and b < 190:
            sp[x, y] = 235
spec = spec.filter(ImageFilter.GaussianBlur(2))
spec.save("assets/earth_spec.jpg", quality=88)
print("wrote assets/earth_spec.jpg", spec.size)

# ---- Moon ------------------------------------------------------------------
moon_src = first_existing("assets/moon_4k.tif", "assets/moon_hi.jpg", "assets/moon.jpg")
moon = Image.open(moon_src).convert("RGB")
moon.save("assets/moon_surface.jpg", quality=92)
print("wrote assets/moon_surface.jpg from", moon_src, moon.size)

# ---- FX: radial glow sprite -------------------------------------------------
S = 256
glow = Image.new("RGBA", (S, S), (255, 255, 255, 0))
gp = glow.load()
c = S / 2
for y in range(S):
    for x in range(S):
        d = math.hypot(x - c, y - c) / c
        if d < 1.0:
            a = int(255 * math.exp(-4.5 * d * d))
            gp[x, y] = (255, 255, 255, a)
glow.save("assets/fx/glow.png")
print("wrote assets/fx/glow.png")

# ---- FX: procedural milky-way band ------------------------------------------
W, H = 2048, 1024
mw = Image.new("RGB", (W, H), (0, 0, 0))
haze = Image.new("L", (W, H), 0)
hd = ImageDraw.Draw(haze)
# soft luminous blobs along a horizontal band (the galactic plane)
for _ in range(420):
    bx = random.uniform(0, W)
    by = H / 2 + random.gauss(0, H * 0.055)
    rr = random.uniform(14, 90)
    a = int(random.uniform(6, 22))
    hd.ellipse([bx - rr, by - rr * 0.45, bx + rr, by + rr * 0.45], fill=a)
haze = haze.filter(ImageFilter.GaussianBlur(24))
# dust lanes: subtract darker streaks
dust = Image.new("L", (W, H), 0)
dd = ImageDraw.Draw(dust)
for _ in range(90):
    bx = random.uniform(0, W)
    by = H / 2 + random.gauss(0, H * 0.03)
    rr = random.uniform(30, 160)
    dd.ellipse([bx - rr, by - rr * 0.22, bx + rr, by + rr * 0.22],
               fill=int(random.uniform(10, 26)))
dust = dust.filter(ImageFilter.GaussianBlur(30))
mpx = mw.load()
hz, dz = haze.load(), dust.load()
for y in range(H):
    for x in range(W):
        v = max(0, hz[x, y] - dz[x, y])
        if v:
            mpx[x, y] = (int(v * 0.75), int(v * 0.8), v)
# faint stars sprinkled everywhere, denser in the band
for _ in range(9000):
    bx = int(random.uniform(0, W - 1))
    in_band = random.random() < 0.62
    by = int(H / 2 + random.gauss(0, H * 0.07)) if in_band else int(random.uniform(0, H - 1))
    if 0 <= by < H:
        v = int(random.uniform(28, 110))
        mpx[bx, by] = (v, v, min(255, int(v * 1.08)))
# floor the black level: the sphere is rendered ADDITIVELY, so any JPEG noise
# above true black shows up as faint polygon shading against space
mw = mw.point(lambda v: max(0, v - 16))
mw.save("assets/fx/milkyway.jpg", quality=92)
print("wrote assets/fx/milkyway.jpg")


# ---- Sounds ------------------------------------------------------------------
SR = 22050


def write_wav(path, samples):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(b"".join(struct.pack("<h", max(-32767, min(32767, int(s * 32767))))
                               for s in samples))
    print("wrote", path)


# engine rumble: brown noise, loopable via end-to-start crossfade
n = SR * 4
x = 0.0
raw = []
for _ in range(n):
    x += random.uniform(-1, 1) * 0.045
    x *= 0.997                       # leak away DC
    raw.append(x)
peak = max(abs(v) for v in raw) or 1.0
raw = [v / peak * 0.8 for v in raw]
fade = SR // 2
loop = list(raw)
for i in range(fade):                # crossfade tail into head
    t = i / fade
    loop[n - fade + i] = raw[n - fade + i] * (1 - t) + raw[i] * t
write_wav("assets/sounds/rumble.wav", loop)

# UI click
click = [math.sin(2 * math.pi * 1400 * t / SR) * math.exp(-t / SR * 90) * 0.5
         for t in range(int(SR * 0.05))]
write_wav("assets/sounds/click.wav", click)

# stage separation: noise burst + low thud
stage = []
for t in range(int(SR * 0.5)):
    ts = t / SR
    v = random.uniform(-1, 1) * math.exp(-ts * 18) * 0.7
    v += math.sin(2 * math.pi * 70 * ts) * math.exp(-ts * 10) * 0.6
    stage.append(v * 0.8)
write_wav("assets/sounds/stage.wav", stage)

# mission chime: two rising notes
chime = []
for t in range(int(SR * 0.8)):
    ts = t / SR
    v = math.sin(2 * math.pi * 740 * ts) * math.exp(-ts * 5) * 0.35
    if ts > 0.16:
        v += math.sin(2 * math.pi * 1108 * (ts - 0.16)) * math.exp(-(ts - 0.16) * 5) * 0.35
    chime.append(v)
write_wav("assets/sounds/chime.wav", chime)
