"""
Background Remover & Compositor  (realistic edition)
------------------------------------------------------
- Removes background from every image in Input/Product/
- Composites each product onto every image in Input/Background/
  with edge feathering, drop shadow, and lighting/color matching
- Saves results to Output/Album0/

Dependencies:
    pip install rembg pillow onnxruntime numpy
"""

import sys
from io import BytesIO
from pathlib import Path
from itertools import product as cartesian_product

try:
    import numpy as np
    from rembg import remove
    from PIL import Image, ImageFilter
except ImportError:
    print("Missing dependencies. Run:\n  pip install rembg pillow onnxruntime numpy")
    sys.exit(1)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).parent
PRODUCT_DIR     = BASE_DIR / "Input" / "Product"
BACKGROUND_DIR  = BASE_DIR / "Input" / "Background"
OUTPUT_DIR      = BASE_DIR / "Output" / "Album0"

SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}

# ── Helpers ────────────────────────────────────────────────────────────────────

def get_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED)


def remove_background(img_path: Path) -> Image.Image:
    """Return an RGBA image with background removed."""
    with open(img_path, "rb") as f:
        raw = f.read()
    result_bytes = remove(raw)
    return Image.open(BytesIO(result_bytes)).convert("RGBA")


def feather_mask(product_rgba: Image.Image, radius: int = 3) -> Image.Image:
    """
    Slightly blur the alpha channel to soften the hard cut-out edge,
    removing fringe / halo artifacts from background removal.
    """
    r, g, b, a = product_rgba.split()
    a = a.filter(ImageFilter.GaussianBlur(radius=radius))
    return Image.merge("RGBA", (r, g, b, a))


def add_drop_shadow(canvas: Image.Image,
                    product_rgba: Image.Image,
                    paste_pos: tuple[int, int],
                    offset: tuple[int, int] = (18, 22),
                    blur: int = 28,
                    opacity: float = 0.50) -> Image.Image:
    """
    Paint a soft, blurred drop shadow under the product.
    The shadow is derived from the product's alpha mask.
    """
    alpha = product_rgba.split()[3]

    # Dark shape at the shadow position
    shadow_shape = Image.new("RGBA", product_rgba.size, (15, 15, 15, int(255 * opacity)))
    shadow_shape.putalpha(alpha)

    shadow_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    sx = paste_pos[0] + offset[0]
    sy = paste_pos[1] + offset[1]
    # Clamp so shadow is always within the canvas
    shadow_layer.paste(shadow_shape, (sx, sy), mask=shadow_shape)
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=blur))

    return Image.alpha_composite(canvas, shadow_layer)


def match_lighting(product_rgba: Image.Image,
                   background_rgb: Image.Image,
                   paste_x: int, paste_y: int,
                   prod_w: int, prod_h: int,
                   color_strength: float = 0.20,
                   brightness_strength: float = 0.35) -> Image.Image:
    """
    Tint and brightness-shift the product so it looks lit by the
    same light source as the background region it will sit on.
    """
    bw, bh = background_rgb.size
    x1, y1 = max(0, paste_x), max(0, paste_y)
    x2, y2 = min(bw, paste_x + prod_w), min(bh, paste_y + prod_h)
    bg_crop = background_rgb.crop((x1, y1, x2, y2))

    bg_arr   = np.array(bg_crop,                     dtype=np.float32)
    prod_arr = np.array(product_rgba.convert("RGB"), dtype=np.float32)

    bg_lum   = float(bg_arr.mean())
    prod_lum = float(prod_arr.mean())

    # Brightness correction factor
    lum_ratio = 1.0
    if prod_lum > 0:
        lum_ratio = float(np.clip(
            1 + (bg_lum / 255 - prod_lum / 255) * brightness_strength,
            0.55, 1.55
        ))

    # Per-channel color tint
    bg_mean   = bg_arr.mean(axis=(0, 1))    # shape (3,)
    prod_mean = prod_arr.mean(axis=(0, 1))
    shift     = (bg_mean - prod_mean) * color_strength

    r, g, b, a = product_rgba.split()
    adjusted = np.clip(prod_arr * lum_ratio + shift, 0, 255).astype(np.uint8)
    adjusted_img = Image.fromarray(adjusted, "RGB")
    ar, ag, ab = adjusted_img.split()
    return Image.merge("RGBA", (ar, ag, ab, a))


def composite(product: Image.Image, background: Image.Image,
              scale: float = 0.75) -> Image.Image:
    """
    Full realistic composite pipeline:
      1. Scale product
      2. Feather mask edges
      3. Match product lighting to background
      4. Add drop shadow
      5. Paste product
    """
    bg = background.convert("RGBA")
    bw, bh = bg.size

    # 1. Scale
    max_dim = int(min(bw, bh) * scale)
    pw, ph  = product.size
    ratio   = min(max_dim / pw, max_dim / ph)
    new_pw, new_ph = int(pw * ratio), int(ph * ratio)
    prod = product.resize((new_pw, new_ph), Image.LANCZOS)

    # Centre position
    x = (bw - new_pw) // 2
    y = (bh - new_ph) // 2

    # 2. Feather edges
    prod = feather_mask(prod, radius=3)

    # 3. Match lighting
    prod = match_lighting(prod, background.convert("RGB"), x, y, new_pw, new_ph)

    # 4. Drop shadow (applied to background canvas before pasting product)
    canvas = add_drop_shadow(bg.copy(), prod, (x, y))

    # 5. Paste product on top of shadow
    canvas.paste(prod, (x, y), mask=prod)

    return canvas.convert("RGB")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    products    = get_images(PRODUCT_DIR)
    backgrounds = get_images(BACKGROUND_DIR)

    if not products:
        print(f"No product images found in {PRODUCT_DIR}")
        sys.exit(1)
    if not backgrounds:
        print(f"No background images found in {BACKGROUND_DIR}")
        sys.exit(1)

    print(f"Products   : {len(products)}")
    print(f"Backgrounds: {len(backgrounds)}")
    print(f"Output dir : {OUTPUT_DIR}\n")

    total = len(products) * len(backgrounds)
    count = 0

    for prod_path, bg_path in cartesian_product(products, backgrounds):
        count += 1
        out_name = f"{prod_path.stem}__{bg_path.stem}.jpg"
        out_path = OUTPUT_DIR / out_name
        print(f"[{count}/{total}] {prod_path.name}  +  {bg_path.name}  →  {out_name}")

        try:
            product_rgba = remove_background(prod_path)
            background   = Image.open(bg_path)
            result       = composite(product_rgba, background)
            result.save(out_path, "JPEG", quality=95)
        except Exception as exc:
            print(f"  ERROR: {exc}")

    print(f"\nDone. {count} image(s) saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
