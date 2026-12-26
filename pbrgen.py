"""Generate a tileable PBR texture set with Gemini.

Gemini makes the albedo; the other maps are derived from it so they stay
pixel-aligned (an image model re-drawing each map would drift).

Usage: python pbrgen.py "rusted steel plate" [out/rust] [--profile metal|stones|rock|brick|scales|concrete|...] [--size 2048]
"""

import argparse
import io
import json
import re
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

# Asking for wrap-around edges sometimes makes the model draw one small tile repeated
# across the frame. This variant asks for one unrepeated patch; pbrgen makes it tile.
PROMPT_NO_REPEAT = """PBR albedo texture of {subject}.
Orthographic top-down view, perfectly flat surface filling the whole frame, no perspective.
One continuous, unique patch of surface: no repetition, no grid, no mirrored or copied areas.
Even scale and density of detail across the whole frame, without large bright or dark patches.
Flat, even, diffuse lighting: no shadows, no highlights, no specular reflections, no vignette.
Physically plausible base color only. Rich high-frequency surface detail.
No text, no watermark, no border, no objects. Square image."""


def generate_albedo(subject: str, key: str, prompt: str = PROMPT) -> Image.Image:
    client = genai.Client(api_key=key)
    resp = client.models.generate_content(
        model=MODEL,
        contents=prompt.format(subject=subject),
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


def make_tileable(img: np.ndarray, shift=None) -> np.ndarray:
    """Cross-fade with a half-offset copy whose seams land where the original is weighted 1.

    For a regular pattern, pass a shift that is a whole number of pattern repeats, so
    the copy's features land on the original's instead of ghosting between them."""
    h, w = img.shape[:2]
    y = np.abs(np.linspace(-1, 1, h))[:, None]
    x = np.abs(np.linspace(-1, 1, w))[None, :]
    # weight 1 in the middle, 0 at the borders, smooth falloff
    d = np.maximum(x, y)
    wgt = np.clip((1 - d) / 0.35, 0, 1)
    wgt = wgt * wgt * (3 - 2 * wgt)
    shifted = np.roll(img, shift or (h // 2, w // 2), axis=(0, 1))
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

def luminance(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def normal_from_height(height: np.ndarray, strength: float) -> np.ndarray:
    """Wrapped central differences, OpenGL (+Y up) convention."""
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 0.5 * strength
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 0.5 * strength
    dx, dy = gblur(dx, 0.7), gblur(dy, 0.7)
    n = np.stack([-dx, dy, np.ones_like(height)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n * 0.5 + 0.5


def ao_from_height(height: np.ndarray, radius: float, depth: float) -> np.ndarray:
    """Darken texels that sit below their neighbourhood."""
    cav = gblur(height, radius) - height
    return np.clip(1 - normalize(cav, 5, 99.5) * depth, 0, 1)


def derive_metal(albedo: np.ndarray) -> dict:
    """Corroded metal: grey unsaturated areas are bare metal, the rest is rust."""
    lum = luminance(albedo)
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

    # Roughness: rust very rough, bare metal semi-polished, both modulated by micro detail.
    micro = normalize(np.abs(detail), 0, 99)
    rough = gblur((1 - metal) * (0.82 + 0.15 * micro) + metal * (0.32 + 0.25 * micro), 0.8)

    return {
        "height": height,
        "normal": normal_from_height(height, 6.0),
        "roughness": rough,
        "metallic": metal,
        "ao": ao_from_height(height, 8, 0.6),
    }


def clean_joints(joints: np.ndarray, size: int) -> np.ndarray:
    """Keep only the large connected joint network: drop small blobs (specks, pores)
    and smooth ragged edges. Labelled on a wrapped copy so joints crossing an edge count
    as one piece."""
    from scipy.ndimage import label

    pad = size // 8
    labels, _ = label(np.pad(joints, pad, mode="wrap"))
    keep = np.bincount(labels.ravel()) >= (size / 40) ** 2
    keep[0] = False
    joints = keep[labels][pad:-pad, pad:-pad]
    return gblur(joints.astype(np.float32), size / 700) > 0.5


def wrapped_distance(joints: np.ndarray) -> np.ndarray:
    """Distance in pixels from each texel to the nearest joint, wrapping at the edges."""
    from scipy.ndimage import distance_transform_edt

    pad = joints.shape[0] // 8
    return distance_transform_edt(~np.pad(joints, pad, mode="wrap"))[pad:-pad, pad:-pad]


def derive_stones(albedo: np.ndarray) -> dict:
    """Packed rounded stones (pebbles, cobbles): dark gaps between domed, non-metal stones."""
    size = albedo.shape[0]
    lum = luminance(albedo)

    # Gaps are much darker than their surroundings.
    local = gblur(lum, size / 40)
    gapness = np.clip((local * 0.7 - lum) / (local * 0.25 + 1e-3), 0, 1)
    gaps = gblur(gapness, size / 600) > 0.35

    # Speckles and pores on a stone are dark too, but small and isolated; real gaps
    # form a large connected network.
    gaps = clean_joints(gaps, size)
    if gaps.mean() < 0.05:
        print(f"warning: only {gaps.mean():.1%} of the image looks like gaps between stones; "
              "for a continuous surface use --profile rock")

    d = wrapped_distance(gaps)
    radius = size * 0.055
    t = np.clip(d / radius, 0, 1)
    dome = np.sqrt(1 - (1 - t) ** 2)  # circular profile: steep at the rim, flat on top

    # Small bumps and grain on the stone surfaces.
    detail = lum - gblur(lum, 4)
    height = normalize(gblur(dome, 1.5) + 0.06 * normalize(detail, 1, 99))

    # Smooth water-worn stone; brighter stones slightly rougher (dusty); gaps rough grit.
    micro = normalize(np.abs(lum - gblur(lum, 2)), 0, 99)
    stone_rough = 0.55 + 0.15 * normalize(gblur(lum, 6)) + 0.1 * micro
    rough = gblur(np.where(dome < 0.3, 0.95, stone_rough), 1.0)

    return {
        "height": height,
        "normal": normal_from_height(height, 18.0),
        "roughness": rough,
        "metallic": np.zeros_like(lum),
        "ao": ao_from_height(height, size / 80, 0.75),
    }


def derive_rock(albedo: np.ndarray) -> dict:
    """Continuous rock surface (granite, sandstone, slate): no gaps, grain-scale relief."""
    size = albedo.shape[0]
    lum = luminance(albedo)
    k = size / 2048  # scale blur radii with resolution

    # Light grains (quartz, feldspar) stand slightly proud of dark ones (biotite, which
    # weathers out first); add gentle large-scale undulation on top.
    grain = gblur(lum, 1.0 * k) - gblur(lum, 10 * k)
    clusters = gblur(lum, 4 * k) - gblur(lum, 60 * k)
    undulation = gblur(lum, 80 * k)
    height = normalize(0.45 * normalize(grain) + 0.35 * normalize(clusters) + 0.20 * normalize(undulation))

    # Dark mica flakes and glassy quartz catch the light; feldspar is matte.
    dark = 1 - normalize(gblur(lum, 1.0 * k))
    micro = normalize(np.abs(lum - gblur(lum, 2 * k)), 0, 99)
    rough = gblur(0.82 - 0.22 * dark ** 2 + 0.08 * micro, 0.8 * k)

    return {
        "height": height,
        "normal": normal_from_height(height, 5.0),
        "roughness": rough,
        "metallic": np.zeros_like(lum),
        "ao": ao_from_height(height, 6 * k, 0.4),
    }


def derive_surface(albedo: np.ndarray, *, weights=(0.45, 0.35, 0.20), scale=1.0,
                   rough=(0.85, 0.85), rough_noise=0.06, strength=5.0, ao=0.5,
                   invert=False) -> dict:
    """General continuous surface, height from brightness (dark = low, or the reverse
    with invert). Presets in SURFACES tune it per material.

    weights:  how much fine grain, mid-size clusters and broad undulation make up height
    scale:    multiplies those feature sizes (bigger for coarse bark, smaller for carpet)
    rough:    roughness at the darkest and the brightest texels
    strength: normal map strength; ao: how dark cavities get in the AO map
    """
    size = max(albedo.shape[:2])
    lum = luminance(albedo)
    k = size / 2048 * scale
    src = 1 - lum if invert else lum

    grain = gblur(src, 1.0 * k) - gblur(src, 10 * k)
    clusters = gblur(src, 4 * k) - gblur(src, 60 * k)
    undulation = gblur(src, 80 * k)
    wg, wc, wu = weights
    height = normalize(wg * normalize(grain) + wc * normalize(clusters) + wu * normalize(undulation))

    bright = normalize(gblur(lum, 1.5 * size / 2048))
    micro = normalize(np.abs(lum - gblur(lum, 2 * size / 2048)), 0, 99) - 0.5
    rlo, rhi = rough
    rough_map = np.clip(gblur(rlo + (rhi - rlo) * bright + rough_noise * micro, 0.8 * size / 2048), 0.02, 1)

    return {
        "height": height,
        "normal": normal_from_height(height, strength),
        "roughness": rough_map,
        "metallic": np.zeros_like(lum),
        "ao": ao_from_height(height, 6 * k, ao),
    }


# Material presets for derive_surface. Roughness pairs are (darkest, brightest).
SURFACES = {
    # Pores and pinholes are low; cement is matte throughout.
    "concrete": dict(weights=(0.45, 0.4, 0.15), rough=(0.92, 0.85), strength=4, ao=0.45),
    # Light aggregate stands out of dark binder; worn stone tops are a bit smoother.
    "asphalt": dict(weights=(0.5, 0.42, 0.08), rough=(0.93, 0.72), strength=7, ao=0.55),
    # Shallow relief, fine striations; smooth bark has a slight sheen.
    "bark_light": dict(weights=(0.35, 0.45, 0.2), scale=1.5, rough=(0.9, 0.75), strength=6, ao=0.5),
    # Deep dark fissures between broad raised plates.
    "bark_heavy": dict(weights=(0.3, 0.35, 0.35), scale=1.8, rough=(0.97, 0.85), strength=12, ao=0.85),
    # Fluffy and very matte; dark hollows between shoots.
    "moss": dict(weights=(0.5, 0.35, 0.15), rough=(0.98, 0.9), strength=6, ao=0.65),
    # Tuft tops are bright, gaps between tufts dark; fibres scatter light.
    "carpet": dict(weights=(0.6, 0.3, 0.1), scale=0.8, rough=(0.99, 0.93), strength=5, ao=0.55),
    # Dry light clods and pebbles sit above dark crevices; damp dark soil is a little smoother.
    "dirt": dict(weights=(0.4, 0.4, 0.2), scale=1.2, rough=(0.82, 0.96), strength=8, ao=0.65),
    # Lit blades sit on top of shadowed soil; waxy blades have some sheen.
    "grass": dict(weights=(0.55, 0.35, 0.1), rough=(0.9, 0.55), strength=8, ao=0.7),
}


def mortar_mask(albedo: np.ndarray) -> np.ndarray:
    """Soft mask of mortar: grey (unsaturated) and fairly light."""
    lum = luminance(albedo)
    mx, mn = albedo.max(-1), albedo.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-3)
    return np.clip((0.32 - sat) / 0.12, 0, 1) * np.clip((lum - 0.3) / 0.12, 0, 1)


def _period(profile: np.ndarray, lo: int, hi: int) -> float:
    """Sub-pixel period of a 1-D signal: coarse autocorrelation peak, refined at the
    farthest whole multiple so per-repeat error is divided down."""
    p = profile - profile.mean()
    n = len(p)
    ac = np.fft.irfft(np.abs(np.fft.rfft(p)) ** 2, n)
    k = lo + int(np.argmax(ac[lo:hi]))
    m = max(1, int((n * 0.6) // k))
    win = max(3, m * 2)
    c = m * k - win + int(np.argmax(ac[m * k - win:m * k + win + 1]))
    y0, y1, y2 = ac[c - 1], ac[c], ac[c + 1]
    off = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if (y0 - 2 * y1 + y2) != 0 else 0.0
    return (c + off) / m


def brick_tile(albedo: np.ndarray, mask_fn=None):
    """Crop a brick-like pattern (bricks, offset scale rows) to a whole number of bond
    repeats so joints meet at the edges. mask_fn gives a soft joint mask (default mortar).

    Returns (cropped image, lattice) where lattice = (course height, half-brick length,
    running) in cropped-image pixels; running is True for half-bond."""
    h, w = albedo.shape[:2]
    m = (mask_fn or mortar_mask)(albedo)
    pv = _period(m.mean(1), 20, h // 4)   # course height
    pj = _period(m.mean(0), 20, w // 4)   # spacing of vertical joints when averaged over courses

    # Running bond: shifting one course down and half a joint-spacing across matches;
    # in stack bond the column average already shows the full brick length.
    def corr(dy, dx):
        return float((m * np.roll(m, (round(dy), round(dx)), axis=(0, 1))).mean())
    running = corr(pv, pj) > corr(pv, 0) * 0.95 and corr(pv, pj) > corr(pv, 2 * pj)
    brick_len = 2 * pj if running else pj

    courses = int(h // pv)
    if running and courses % 2:
        courses -= 1  # half-bond repeats every two courses
    bricks = int(w // brick_len)
    th, tw = round(courses * pv), round(bricks * brick_len)
    print(f"lattice: row {pv:.1f}px, unit {brick_len:.1f}px, "
          f"{'offset' if running else 'stacked'} rows; tile = {courses} rows x {bricks} units "
          f"({tw}x{th}px)")
    return albedo[:th, :tw], (pv, brick_len / 2 if running else brick_len, running)


def lattice_shift(lattice, src_hw, out_hw):
    """A shift near half the tile that is a whole number of bond repeats, in output pixels."""
    pv, ph, running = lattice
    h, w = src_hw
    out_h, out_w = out_hw
    courses = round(h / 2 / pv)
    dx = round(w / 2 / (2 * ph if running else ph)) * (2 * ph if running else ph)
    if running and courses % 2:
        dx += ph  # an odd number of courses down lands half a brick across
    return round(courses * pv * out_h / h), round(dx * out_w / w) % out_w


def derive_brick(albedo: np.ndarray) -> dict:
    """Brick or block masonry: flat units with worn edges, recessed mortar joints.
    Mortar is found by colour (grey and fairly light), so it works for light mortar
    between red, brown or dark bricks."""
    size = max(albedo.shape[:2])
    lum = luminance(albedo)
    mortar = clean_joints(gblur(mortar_mask(albedo), size / 1000) > 0.5, size)
    if mortar.mean() < 0.04:
        print(f"warning: only {mortar.mean():.1%} of the image looks like mortar; "
              "dark mortar is not detected by the brick profile")

    # Flat-topped bricks with a short rounded bevel down to the mortar.
    t = np.clip(wrapped_distance(mortar) / (size * 0.008), 0, 1)
    bevel = np.sqrt(1 - (1 - t) ** 2)

    # Pits and chips on the brick faces; sandy grain in the mortar.
    detail = normalize(lum - gblur(lum, 5), 1, 99) - 0.5
    coarse = normalize(gblur(lum, 2) - gblur(lum, 20), 1, 99) - 0.5
    face = 0.08 * detail + 0.06 * coarse
    height = normalize(gblur(0.25 + 0.75 * bevel, 1.0) + face * np.where(mortar, 0.4, 1.0))

    # Fired clay is matte; over-burnt (dark) bricks are partly vitrified and shinier.
    micro = normalize(np.abs(lum - gblur(lum, 2)), 0, 99)
    dark = np.clip((0.25 - gblur(lum, 8)) / 0.15, 0, 1)
    brick_rough = 0.85 - 0.25 * dark + 0.08 * micro
    rough = gblur(np.where(mortar, 0.93, brick_rough), 1.0)

    return {
        "height": height,
        "normal": normal_from_height(height, 14.0),
        "roughness": rough,
        "metallic": np.zeros_like(lum),
        "ao": ao_from_height(height, size / 150, 0.6),
    }


def outline_mask(albedo: np.ndarray) -> np.ndarray:
    """Soft mask of dark outlines (scale edges), relative to local brightness."""
    lum = luminance(albedo)
    local = gblur(lum, max(albedo.shape[:2]) / 40)
    return np.clip((local * 0.6 - lum) / (local * 0.2 + 1e-3), 0, 1)


def arcs_point_up(outline: np.ndarray) -> bool:
    """Do the scale outlines bulge upward (n-shaped) rather than downward (u-shaped)?
    Matches the outline against upper and lower half-circle templates of the scale radius."""
    h, w = outline.shape
    width = _period(outline.mean(0).astype(np.float32), 10, w // 4)  # outline spacing across
    best = {}
    for up in (True, False):
        votes = []
        for r in (width * 0.5, width * 0.7, width):  # unsure if spacing is a half or whole scale
            yy, xx = np.mgrid[-int(r) - 2:int(r) + 3, -int(r) - 2:int(r) + 3]
            ring = (np.abs(np.hypot(yy, xx) - r) < 1.5) & ((yy < 0) if up else (yy > 0))
            k = np.zeros((h, w), np.float32)
            k[yy[ring] % h, xx[ring] % w] = 1 / ring.sum()
            resp = np.fft.irfft2(np.fft.rfft2(outline.astype(np.float32)) * np.conj(np.fft.rfft2(k)), s=(h, w))
            votes.append(np.percentile(resp, 99.9))
        best[up] = max(votes)
    return best[True] > best[False]


def derive_scales(albedo: np.ndarray) -> dict:
    """Overlapping scales (fish, reptile, roof shingles). Each scale is highest just inside
    its free rim and slopes down to where the next row's rims overlap it; the arc direction
    is detected from the outlines."""
    size = max(albedo.shape[:2])
    lum = luminance(albedo)
    outline = clean_joints(gblur(outline_mask(albedo), size / 1000) > 0.5, size)

    # Per column, distance to the nearest outline above and below (wrapping vertically).
    h = outline.shape[0]
    tall = np.concatenate([outline] * 3, 0)
    rows = np.broadcast_to(np.arange(3 * h, dtype=np.float32)[:, None], tall.shape)
    above = np.maximum.accumulate(np.where(tall, rows, -np.inf), axis=0)
    below = np.minimum.accumulate(np.where(tall, rows, np.inf)[::-1], axis=0)[::-1]
    d_up = np.minimum(rows - above, h)[h:2 * h]
    d_down = np.minimum(below - rows, h)[h:2 * h]
    up = arcs_point_up(outline)
    print(f"scale rims bulge {'up' if up else 'down'}")
    # Rims bulging up: a scale's own rim is above the texel, so it's high near the outline above.
    ramp = (d_down if up else d_up) / np.maximum(d_up + d_down, 1)
    # Columns grazing the steep sides of an arc give streaks; blur them out. The rim
    # factor below puts the sharp drop back at the outlines.
    ramp = gblur(ramp, size / 250)

    # Round the rim off slightly and add the fine surface texture.
    rim = np.clip(wrapped_distance(outline) / (size * 0.004), 0, 1)
    rim = np.sqrt(1 - (1 - rim) ** 2)
    detail = normalize(lum - gblur(lum, 3), 1, 99) - 0.5
    height = normalize(gblur(ramp ** 1.3 * (0.3 + 0.7 * rim), 1.2) + 0.04 * detail)

    # Wet, glossy scales; the crevice at each outline is duller.
    micro = normalize(np.abs(lum - gblur(lum, 2)), 0, 99)
    rough = gblur(np.where(outline, 0.6, 0.28 + 0.1 * micro), 1.0)

    return {
        "height": height,
        "normal": normal_from_height(height, 10.0),
        "roughness": rough,
        "metallic": np.zeros_like(lum),
        "ao": ao_from_height(height, size / 150, 0.6),
    }


PROFILES = {"metal": derive_metal, "stones": derive_stones, "rock": derive_rock, "brick": derive_brick,
            "scales": derive_scales}
# Profiles for regular offset-row patterns: tile them on their own lattice, using this joint mask.
LATTICE_MASKS = {"brick": mortar_mask, "scales": outline_mask}
PROFILES.update({name: (lambda a, _kw=kw: derive_surface(a, **_kw)) for name, kw in SURFACES.items()})


def find_repeat(img: np.ndarray) -> np.ndarray:
    """Gemini sometimes 'tiles' by drawing a 2x2 grid of one tile. Keep just one."""
    lum = luminance(img)
    h, w = lum.shape
    neighbour = np.abs(np.diff(lum, axis=0)).mean()
    v = np.abs(lum[h // 2:] - lum[:h - h // 2]).mean()
    hz = np.abs(lum[:, w // 2:] - lum[:, :w - w // 2]).mean()
    if v < neighbour * 1.2 and hz < neighbour * 1.2:
        print("input is a 2x2 repeat; using a single tile")
        return img[: h // 2, : w // 2]
    return img


def wrap_resize(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Resize with wrapped borders, so an image that tiles still tiles afterwards."""
    h, w = img.shape[:2]
    pad = max(4, max(h, w) // 64)
    padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="wrap")
    sy, sx = out_h / h, out_w / w
    big = Image.fromarray((padded * 255 + 0.5).astype(np.uint8)).resize(
        (round(padded.shape[1] * sx), round(padded.shape[0] * sy)), Image.LANCZOS)
    py, px = round(pad * sy), round(pad * sx)
    return np.asarray(big, dtype=np.float32)[py:py + out_h, px:px + out_w] / 255.0


def wraps(img: np.ndarray) -> bool:
    """True if the opposite edges already meet without a seam.

    Compares the jump across each edge with the typical jump between adjacent rows or
    columns, on a lightly blurred copy so grain in noisy textures (rust) can't hide a
    seam. Seamless images score about 0.8-0.95, a visible seam 1.25 or more.
    """
    lum = gblur(luminance(img), 2)
    v = np.abs(lum[0] - lum[-1]).mean() / np.abs(np.diff(lum, axis=0)).mean()
    h = np.abs(lum[:, 0] - lum[:, -1]).mean() / np.abs(np.diff(lum, axis=1)).mean()
    return v < 1.1 and h < 1.1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subject")
    ap.add_argument("outdir", nargs="?", help="default: out/<subject as a slug>")
    ap.add_argument("--size", type=int, default=2048, help="length of the longer side")
    ap.add_argument("--albedo", help="reuse an existing albedo instead of calling Gemini")
    ap.add_argument("--no-repeat", action="store_true",
                    help="don't ask the model for wrapping edges (use if it draws a repeated tile)")
    ap.add_argument("--profile", choices=PROFILES, default="metal", help="how to derive the other maps")
    args = ap.parse_args()

    out = Path(args.outdir or Path("out") / re.sub(r"[^a-z0-9]+", "_", args.subject.lower()).strip("_"))
    out.mkdir(parents=True, exist_ok=True)
    key = (Path(__file__).parent / "keys" / "gemini.txt").read_text().strip()

    if args.albedo:
        img = Image.open(args.albedo).convert("RGB")
    else:
        img = generate_albedo(args.subject, key, PROMPT_NO_REPEAT if args.no_repeat else PROMPT)
        img.save(out / "raw_gemini.png")
    albedo = find_repeat(np.asarray(img, dtype=np.float32) / 255.0)
    tiles = wraps(albedo)
    shift = None
    lattice = None
    if not tiles and args.profile in LATTICE_MASKS:
        # Crop to whole pattern repeats; the result is generally not square.
        albedo, lattice = brick_tile(albedo, LATTICE_MASKS[args.profile])
    h, w = albedo.shape[:2]
    out_h, out_w = round(args.size * h / max(h, w)), round(args.size * w / max(h, w))
    if lattice:
        shift = lattice_shift(lattice, (h, w), (out_h, out_w))
    albedo = wrap_resize(albedo, out_h, out_w)
    albedo = delight(albedo)
    if tiles:
        print("input already tiles; skipping seam blend")
    else:
        albedo = make_tileable(albedo, shift)
    save(albedo, out / "albedo.png")

    for name, m in PROFILES[args.profile](albedo).items():
        save(m, out / f"{name}.png")

    # Packed ORM (R=AO, G=roughness, B=metallic) for glTF / Unreal.
    maps = {n: np.asarray(Image.open(out / f"{n}.png"), dtype=np.float32) / 65535 for n in ("ao", "roughness", "metallic")}
    save(np.stack([maps["ao"], maps["roughness"], maps["metallic"]], -1), out / "orm.png")

    # 2x2 tiling preview to check seams.
    tile = Image.open(out / "albedo.png")
    tw, th = tile.width // 2, tile.height // 2
    tile = tile.resize((tw, th))
    prev = Image.new("RGB", (tw * 2, th * 2))
    for i in range(2):
        for j in range(2):
            prev.paste(tile, (i * tw, j * th))
    prev.save(out / "preview_tiled.png")
    # Record how the set was made, for catalog.py. Re-deriving from an existing albedo
    # keeps the subject that generated it.
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if not args.albedo or "subject" not in meta:
        meta["subject"] = args.subject
        meta["model"] = MODEL
        meta["prompt"] = "no-repeat" if args.no_repeat else "default"
    meta["profile"] = args.profile
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
