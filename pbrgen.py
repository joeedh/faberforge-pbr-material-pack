"""Generate a tileable PBR texture set with Gemini.

Gemini makes the albedo; the other maps are derived from it so they stay
pixel-aligned (an image model re-drawing each map would drift).

Usage: python pbrgen.py "rusted steel plate" out/rust [--size 2048]
"""

import argparse
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from google import genai
from google.genai import types

MODEL = "gemini-3-pro-image"

PROMPT = """Seamless tileable PBR albedo texture of {subject}.
Orthographic top-down view, perfectly flat surface filling the whole frame, no perspective.
Flat, even, diffuse lighting: no shadows, no highlights, no specular reflections, no vignette.
Physically plausible base color only. Rich high-frequency surface detail.
No text, no watermark, no border, no objects. Square image. The left/right and top/bottom
edges must wrap seamlessly."""


def generate_albedo(subject: str, key: str) -> Image.Image:
    client = genai.Client(api_key=key)
    resp = client.models.generate_content(
        model=MODEL,
        contents=PROMPT.format(subject=subject),
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            image_config=types.ImageConfig(aspect_ratio="1:1", image_size="2K"),
        ),
    )
    for part in resp.candidates[0].content.parts:
        if part.inline_data is not None:
            return Image.open(io.BytesIO(part.inline_data.data)).convert("RGB")
    sys.exit(f"No image returned: {resp.text}")


# ---------- helpers (float32 arrays in [0,1]) ----------

def gblur(a: np.ndarray, radius: float) -> np.ndarray:
    """Gaussian blur that wraps around edges, so derived maps tile too."""
    h, w = a.shape[:2]
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    kernel = np.exp(-2 * (np.pi * radius) ** 2 * (fx * fx + fy * fy))
    if a.ndim == 3:
        kernel = kernel[..., None]
    return np.fft.irfft2(np.fft.rfft2(a, axes=(0, 1)) * kernel, s=(h, w), axes=(0, 1)).astype(np.float32)


def normalize(a: np.ndarray, lo_pct=1, hi_pct=99) -> np.ndarray:
    lo, hi = np.percentile(a, [lo_pct, hi_pct])
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)


def make_tileable(img: np.ndarray) -> np.ndarray:
    """Cross-fade with a half-offset copy whose seams land where the original is weighted 1."""
    h, w = img.shape[:2]
    y = np.abs(np.linspace(-1, 1, h))[:, None]
    x = np.abs(np.linspace(-1, 1, w))[None, :]
    # weight 1 in the middle, 0 at the borders, smooth falloff
    d = np.maximum(x, y)
    wgt = np.clip((1 - d) / 0.35, 0, 1)
    wgt = wgt * wgt * (3 - 2 * wgt)
    shifted = np.roll(img, (h // 2, w // 2), axis=(0, 1))
    wgt = wgt[..., None] if img.ndim == 3 else wgt
    return img * wgt + shifted * (1 - wgt)


def delight(rgb: np.ndarray) -> np.ndarray:
    """Remove large-scale lighting gradients, keep local color."""
    lum = rgb.mean(-1, keepdims=True)
    low = gblur(lum, rgb.shape[0] / 8)
    return np.clip(rgb * (lum.mean() / np.maximum(low, 1e-3)), 0, 1)


def save(a: np.ndarray, path: Path):
    a = np.clip(a, 0, 1)
    if a.ndim == 2:
        Image.fromarray((a * 65535).astype(np.uint16)).save(path)  # 16-bit grayscale
    else:
        Image.fromarray((a * 255 + 0.5).astype(np.uint8)).save(path)


# ---------- map derivation ----------

def derive_maps(albedo: np.ndarray) -> dict:
    r, g, b = albedo[..., 0], albedo[..., 1], albedo[..., 2]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    mx, mn = albedo.max(-1), albedo.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-3)

    # Bare metal: grey (low saturation) and not dark. Rust/scale: saturated or dark.
    metal = np.clip((0.28 - sat) / 0.14, 0, 1) * np.clip((lum - 0.22) / 0.15, 0, 1)
    metal = normalize(gblur(metal, 1.5), 0, 100)
    metal = np.clip((metal - 0.25) / 0.5, 0, 1)

    # Height: rust builds up above the metal; flakes are bright-ish ridges, pits are dark.
    detail = lum - gblur(lum, 12)
    medium = gblur(lum, 3) - gblur(lum, 40)
    rust_bulk = gblur(1 - metal, 6)
    height = normalize(0.45 * normalize(rust_bulk) + 0.35 * normalize(medium) + 0.20 * normalize(detail))

    # Normal map from wrapped central differences (OpenGL / +Y up convention).
    strength = 6.0
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 0.5 * strength
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 0.5 * strength
    dx, dy = gblur(dx, 0.7), gblur(dy, 0.7)
    n = np.stack([-dx, dy, np.ones_like(height)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    normal = n * 0.5 + 0.5

    # AO from cavities: how far below the local average each texel sits.
    cav = gblur(height, 8) - height
    ao = np.clip(1 - normalize(cav, 5, 99.5) * 0.6, 0, 1)

    # Roughness: rust very rough, bare metal semi-polished, both modulated by micro detail.
    micro = normalize(np.abs(detail), 0, 99)
    rough = (1 - metal) * (0.82 + 0.15 * micro) + metal * (0.32 + 0.25 * micro)
    rough = gblur(rough, 0.8)

    # Albedo correction: metals carry their reflectance in albedo; keep rust slightly dimmer.
    return {
        "height": height,
        "normal": normal,
        "roughness": rough,
        "metallic": metal,
        "ao": ao,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subject")
    ap.add_argument("outdir")
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--albedo", help="reuse an existing albedo instead of calling Gemini")
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    key = (Path(__file__).parent / "keys" / "gemini.txt").read_text().strip()

    if args.albedo:
        img = Image.open(args.albedo).convert("RGB")
    else:
        img = generate_albedo(args.subject, key)
        img.save(out / "raw_gemini.png")
    img = img.resize((args.size, args.size), Image.LANCZOS)

    albedo = np.asarray(img, dtype=np.float32) / 255.0
    albedo = make_tileable(delight(albedo))
    save(albedo, out / "albedo.png")

    for name, m in derive_maps(albedo).items():
        save(m, out / f"{name}.png")

    # Packed ORM (R=AO, G=roughness, B=metallic) for glTF / Unreal.
    maps = {n: np.asarray(Image.open(out / f"{n}.png"), dtype=np.float32) / 65535 for n in ("ao", "roughness", "metallic")}
    save(np.stack([maps["ao"], maps["roughness"], maps["metallic"]], -1), out / "orm.png")

    # 2x2 tiling preview to check seams.
    tile = Image.open(out / "albedo.png")
    s = args.size // 2
    tile = tile.resize((s, s))
    prev = Image.new("RGB", (s * 2, s * 2))
    for i in range(2):
        for j in range(2):
            prev.paste(tile, (i * s, j * s))
    prev.save(out / "preview_tiled.png")
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
