"""Generate orbital.ico — the application / window icon. Run once: python make_icon.py"""
from PIL import Image, ImageDraw

S = 1024
img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
cx = cy = S // 2

# round badge background
d.ellipse([20, 20, S - 20, S - 20], fill=(8, 16, 32, 255))
d.ellipse([20, 20, S - 20, S - 20], outline=(40, 70, 120, 255), width=10)

# orbit ring (wide + short = tilted in perspective)
ow, oh = 400, 150
d.ellipse([cx - ow, cy - oh, cx + ow, cy + oh], outline=(90, 209, 255, 255), width=16)

# Earth, shaded with offset lighter discs then masked to a circle
er = 210
earth = Image.new("RGBA", (S, S), (0, 0, 0, 0))
ed = ImageDraw.Draw(earth)
ed.ellipse([cx - er, cy - er, cx + er, cy + er], fill=(14, 58, 122, 255))
ed.ellipse([cx - er + 45, cy - er + 35, cx + er - 15, cy + er - 25], fill=(42, 108, 214, 255))
ed.ellipse([cx - er + 105, cy - er + 80, cx + er - 70, cy + er - 80], fill=(95, 168, 232, 255))
mask = Image.new("L", (S, S), 0)
ImageDraw.Draw(mask).ellipse([cx - er, cy - er, cx + er, cy + er], fill=255)
img.paste(earth, (0, 0), mask)

# spacecraft on the orbit (right side), with a soft glow
d.ellipse([cx + ow - 40, cy - 40, cx + ow + 40, cy + 40], fill=(90, 209, 255, 70))
d.ellipse([cx + ow - 22, cy - 22, cx + ow + 22, cy + 22], fill=(232, 240, 245, 255))

final = img.resize((256, 256), Image.LANCZOS)
final.save("orbital.ico", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
print("wrote orbital.ico")
