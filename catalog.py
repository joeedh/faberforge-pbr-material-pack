"""Build catalog.json: one entry per texture set in out/, from each set's meta.json
plus what is actually on disk (files, dimensions, bit depth).

Usage: python catalog.py
"""

import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).parent
OUT = ROOT / "out"

# What each map holds and how a renderer should read it.
MAPS = {
    "albedo": dict(color_space="sRGB", description="Base color"),
    "normal": dict(color_space="linear", description="Tangent-space normal, OpenGL convention (+Y up); flip green for DirectX"),
    "height": dict(color_space="linear", description="Displacement, 0 = lowest, 1 = highest"),
    "roughness": dict(color_space="linear", description="Roughness, 0 = mirror, 1 = fully rough"),
    "metallic": dict(color_space="linear", description="Metalness, 0 = dielectric, 1 = metal"),
    "ao": dict(color_space="linear", description="Ambient occlusion, 1 = unoccluded"),
    "orm": dict(color_space="linear", description="Packed R = AO, G = roughness, B = metallic (glTF / Unreal)"),
}
EXTRAS = {
    "preview_tiled": "Albedo repeated 2x2, for checking seams",
    "raw_gemini": "Unprocessed image from the model, before tiling and delighting",
}


def image_info(path: Path) -> dict:
    with Image.open(path) as im:
        bits = 16 if im.mode in ("I;16", "I") else 8
        channels = {"L": 1, "I;16": 1, "I": 1, "RGB": 3, "RGBA": 4}.get(im.mode, len(im.getbands()))
        return {"file": path.relative_to(ROOT).as_posix(), "width": im.width, "height": im.height,
                "channels": channels, "bit_depth": bits}


def main():
    sets = []
    for d in sorted(p for p in OUT.iterdir() if (p / "meta.json").exists()):
        meta = json.loads((d / "meta.json").read_text())
        maps = {}
        for name, info in MAPS.items():
            f = d / f"{name}.png"
            if f.exists():
                maps[name] = {**image_info(f), **info}
        extras = {name: {**image_info(d / f"{name}.png"), "description": desc}
                  for name, desc in EXTRAS.items() if (d / f"{name}.png").exists()}
        albedo = maps["albedo"]
        sets.append({
            "id": d.name,
            "title": meta.get("title", d.name.replace("_", " ").capitalize()),
            "subject": meta.get("subject"),
            "profile": meta.get("profile"),
            "model": meta.get("model"),
            # which pbrgen prompt template wrapped the subject: "default" or "no-repeat"
            "prompt": meta.get("prompt", "default"),
            "width": albedo["width"],
            "height": albedo["height"],
            "tileable": True,
            "maps": maps,
            "extras": extras,
        })

    catalog = {
        "name": "texai PBR texture sets",
        "generator": "pbrgen.py (albedo from Gemini; other maps derived from the albedo)",
        "license": {
            "textures": {"spdx": "CC0-1.0", "file": "LICENSE-CC0"},
            "code": {"spdx": "MIT", "file": "LICENSE"},
        },
        "count": len(sets),
        "sets": sets,
    }
    (ROOT / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n")
    print(f"catalog.json: {len(sets)} sets")


if __name__ == "__main__":
    main()
