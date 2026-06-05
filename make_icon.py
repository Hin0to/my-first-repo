"""Generates watchdog.ico — a red upside-down triangle with an eye, on black."""
from PIL import Image, ImageDraw

SIZE = 256
img = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 255))
draw = ImageDraw.Draw(img)

pad = SIZE * 0.18
# Upside-down triangle: two top corners + one bottom-center point
triangle = [
    (pad, pad),                 # top-left
    (SIZE - pad, pad),          # top-right
    (SIZE / 2, SIZE - pad),     # bottom-center
]
draw.polygon(triangle, fill=(229, 57, 53, 255))  # red

# Eye in the upper-middle of the triangle (where it's widest)
cx, cy = SIZE / 2, SIZE * 0.42
ew, eh = SIZE * 0.20, SIZE * 0.115   # eye (sclera) half-width / half-height
draw.ellipse([cx - ew, cy - eh, cx + ew, cy + eh], fill=(255, 255, 255, 255))

ir = SIZE * 0.085                    # iris
draw.ellipse([cx - ir, cy - ir, cx + ir, cy + ir], fill=(20, 20, 20, 255))

pr = SIZE * 0.030                    # highlight
draw.ellipse([cx - ir * 0.4 - pr, cy - ir * 0.4 - pr,
              cx - ir * 0.4 + pr, cy - ir * 0.4 + pr], fill=(255, 255, 255, 255))

# Save as a multi-resolution .ico
img.save("watchdog.ico", sizes=[(16, 16), (32, 32), (48, 48), (64, 64),
                                (128, 128), (256, 256)])
print("Wrote watchdog.ico")
