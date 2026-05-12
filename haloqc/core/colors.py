"""
Color palette and HALO LineColor encoding, with selectable schemes.

HALO stores annotation colors as a packed 24-bit integer in the LineColor
attribute. The encoding is:
    value = (B << 16) | (G << 8) | R

This is HALO's native format - low-byte-is-R convention (reverse of
standard 0xRRGGBB hex notation).

================================================================
Color schemes
================================================================
Two independent schemes are configured globally:
- a separator scheme (used for tissue layers like Tissue_03)
- a bilateral scheme (used for ipsi/contra pairs like Tissue_03 - Ipsi)

Both default to "spectral_alternating" / "spectral_pairs", which produce
maximally-distinct neighbors using rainbow alternation. Switch via
`set_active_separator_scheme(name)` and `set_active_bilateral_scheme(name)`.

After switching, callers should re-derive colors on existing AnnotationFile
layers by calling `recolor_annotation_file(af)`. Future calls to
`halo_line_color_for_layer()` automatically use whichever scheme is active.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

# ---------------------------------------------------------------------------
# Encoding helpers
# ---------------------------------------------------------------------------

def hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
    s = hex_str.lstrip("#")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def rgb_to_halo_int(r: int, g: int, b: int) -> int:
    """HALO packs color as B*65536 + G*256 + R (low-byte-is-red)."""
    return (b << 16) | (g << 8) | r


def halo_int_to_rgb(value: int) -> tuple[int, int, int]:
    r = value & 0xFF
    g = (value >> 8) & 0xFF
    b = (value >> 16) & 0xFF
    return (r, g, b)


# ---------------------------------------------------------------------------
# Lightness/RGB helpers
# ---------------------------------------------------------------------------

def _adjust_lightness(rgb: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    """factor > 1: interpolate toward white; < 1: toward black; == 1: no change.

    Works in linear RGB rather than HSL because HSL-lightness scaling produces
    oversaturated colors for already-bright base hues (a pink at L=0.7 darkens
    through a saturated red-pink that can be mistaken for a different hue).
    Linear RGB toward white/black preserves chroma ratio cleanly.
    """
    r, g, b = rgb
    if factor >= 1.0:
        t = min(factor - 1.0, 1.0)
        return (
            int(round(r + (255 - r) * t)),
            int(round(g + (255 - g) * t)),
            int(round(b + (255 - b) * t)),
        )
    t = 1.0 - factor
    return (
        int(round(r * (1 - t))),
        int(round(g * (1 - t))),
        int(round(b * (1 - t))),
    )


def _hsl_to_rgb(h: float, s: float, l: float) -> tuple[int, int, int]:
    """Convert HSL (h in [0, 360), s, l in [0, 1]) to (r, g, b) ints."""
    import colorsys
    r, g, b = colorsys.hls_to_rgb(h / 360.0, l, s)
    return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))


# ---------------------------------------------------------------------------
# Name parsing
# ---------------------------------------------------------------------------

def _parse_bilateral_name(name: str) -> tuple[str, str | None]:
    if name.endswith(" - Ipsi"):
        return name[:-len(" - Ipsi")], "ipsi"
    if name.endswith(" - Contra"):
        return name[:-len(" - Contra")], "contra"
    return name, None


def _tissue_number_from_base(base: str) -> int:
    """Extract integer from 'Tissue_03' -> 2 (0-indexed for palette)."""
    m = re.search(r"(\d+)", base)
    if m:
        return int(m.group(1)) - 1
    return abs(hash(base)) % 1000  # fallback for custom names like 'Cortex_L'


# ---------------------------------------------------------------------------
# Separator schemes (color a tissue from its name)
# ---------------------------------------------------------------------------

# 10 high-saturation hues spanning ROYGBIV. The last entry stops at deep violet
# rather than wrapping into magenta/pink — important for the "alternating"
# scheme so picks from the back end yield indigo/violet, not pinks.
_RAINBOW_HUES = [
    0,    # red
    25,   # orange
    50,   # yellow
    90,   # yellow-green
    140,  # green
    170,  # teal/cyan
    200,  # sky blue
    230,  # blue
    260,  # indigo
    290,  # violet
]

def _rainbow_alternating_palette(n: int) -> list[tuple[int, int, int]]:
    """Build n colors by zigzagging from opposite ends of ROYGBIV.

    For your spec: T01=red, T02=violet, T03=orange, T04=indigo, T05=yellow...
    The pattern is: pick from the front, then from the back, then 2nd from
    front, then 2nd from back, alternating until we have n colors.

    For high saturation and uniform lightness, we use HSL with S=0.85, L=0.55.
    """
    # Fixed S/L for visual consistency
    S, L = 0.85, 0.55

    # Take 12 hues, then zigzag through them: index 0, 11, 1, 10, 2, 9, ...
    half = len(_RAINBOW_HUES) // 2
    order: list[int] = []
    for i in range(half):
        order.append(i)                            # front
        order.append(len(_RAINBOW_HUES) - 1 - i)   # back
    # Repeat the cycle if more than 12 tissues
    colors = []
    for k in range(n):
        h = _RAINBOW_HUES[order[k % len(order)]]
        # If we wrap, slightly shift L so a 13th tissue isn't identical to a 1st
        cycle = k // len(order)
        l_adj = L + (0.10 * (cycle % 2)) - (0.05 * (cycle // 2))
        l_adj = max(0.30, min(0.75, l_adj))
        colors.append(_hsl_to_rgb(h, S, l_adj))
    return colors


def _sequential_rainbow_palette(n: int) -> list[tuple[int, int, int]]:
    """Straight ROYGBIV walk: T01=red, T02=orange, T03=yellow, ..."""
    S, L = 0.85, 0.55
    colors = []
    for k in range(n):
        # Distribute hues uniformly across 0..330 (avoid wrapping back to red)
        if n > 1:
            h = (k * 330.0) / (n - 1) if n > 1 else 0
        else:
            h = 0
        colors.append(_hsl_to_rgb(h, S, L))
    return colors


# Wong 2011 colorblind-safe palette (8 colors, deuteranopia/protanopia friendly)
_WONG_PALETTE = [
    (0, 0, 0),         # black
    (230, 159, 0),     # orange
    (86, 180, 233),    # sky blue
    (0, 158, 115),     # bluish green
    (240, 228, 66),    # yellow
    (0, 114, 178),     # blue
    (213, 94, 0),      # vermillion
    (204, 121, 167),   # reddish purple
]

def _colorblind_safe_palette(n: int) -> list[tuple[int, int, int]]:
    """Wong palette, drop pure black so it never shows on a dark canvas."""
    pal = _WONG_PALETTE[1:]  # skip black for dark backgrounds
    return [pal[k % len(pal)] for k in range(n)]


def _monochrome_palette(n: int) -> list[tuple[int, int, int]]:
    """Grayscale gradient from light gray to white. For publication figures."""
    if n <= 1:
        return [(220, 220, 220)]
    colors = []
    for k in range(n):
        # Range 100..235 so all gray on dark bg, all distinguishable
        v = int(round(100 + (k / (n - 1)) * 135))
        colors.append((v, v, v))
    return colors


# Define the available separator schemes
SEPARATOR_SCHEMES: dict[str, dict] = {
    "spectral_alternating": {
        "label": "Spectral Alternating (default)",
        "description": "Rainbow with opposite-end zigzag — adjacent tissues maximally different.",
        "fn": _rainbow_alternating_palette,
    },
    "sequential_rainbow": {
        "label": "Sequential Rainbow",
        "description": "Straight ROYGBIV walk through the tissue count.",
        "fn": _sequential_rainbow_palette,
    },
    "colorblind_safe": {
        "label": "Colorblind-Safe (Wong)",
        "description": "Wong 2011 palette, deuteranopia/protanopia friendly.",
        "fn": _colorblind_safe_palette,
    },
    "monochrome": {
        "label": "Monochrome (publication)",
        "description": "Grayscale gradient for publication figures.",
        "fn": _monochrome_palette,
    },
}

DEFAULT_SEPARATOR_SCHEME = "spectral_alternating"


# ---------------------------------------------------------------------------
# Bilateral schemes (color a layer from its name + side)
# ---------------------------------------------------------------------------

# Each bilateral scheme is a function: (base_name, side, tissue_idx) -> rgb
# where side is "ipsi" or "contra".

IPSI_LIGHTNESS_FACTOR = 1.30   # toward white
CONTRA_LIGHTNESS_FACTOR = 0.65  # toward black


def _bilateral_paired_lightness(base_name, side, tissue_idx, separator_scheme):
    """Same hue per tissue, ipsi=lighter, contra=darker. Default."""
    fn = SEPARATOR_SCHEMES[separator_scheme]["fn"]
    # Generate enough colors to cover this index (avoid recomputing tiny
    # palettes on every call by always producing at least 12)
    palette = fn(max(tissue_idx + 1, 12))
    base_rgb = palette[tissue_idx % len(palette)]
    if side == "ipsi":
        return _adjust_lightness(base_rgb, IPSI_LIGHTNESS_FACTOR)
    if side == "contra":
        return _adjust_lightness(base_rgb, CONTRA_LIGHTNESS_FACTOR)
    return base_rgb


def _bilateral_ipsi_red_contra_blue(base_name, side, tissue_idx, separator_scheme):
    """Ipsi = shades of red, Contra = shades of blue. Lightness varies by
    tissue index so individual tissues remain distinguishable within each side.
    """
    # Spread lightness so 8 tissues span ~ 0.30..0.70 lightness
    # (still readable on a dark canvas at the dark end)
    span = 0.40
    base_l = 0.45
    # Distribute lightness, alternating high/low so neighbors differ
    n_steps = max(tissue_idx + 1, 8)
    half = (n_steps + 1) // 2
    if tissue_idx % 2 == 0:
        l = base_l + (tissue_idx // 2) * (span / max(half - 1, 1))
    else:
        l = base_l - (tissue_idx // 2 + 1) * (span / max(half, 1))
    l = max(0.30, min(0.75, l))
    if side == "ipsi":
        return _hsl_to_rgb(0, 0.85, l)         # red
    if side == "contra":
        return _hsl_to_rgb(220, 0.85, l)        # blue
    # No-side fallback — shouldn't happen for bilateral output, but be safe
    return _hsl_to_rgb(120, 0.85, l)            # green


def _bilateral_warm_cool(base_name, side, tissue_idx, separator_scheme):
    """Anatomical: ipsi = warm hues (red/orange/yellow), contra = cool (blue/cyan/purple).
    Each tissue gets a unique hue within its temperature range.
    """
    S, L = 0.85, 0.55
    # Warm range: 0..60 (red->yellow), Cool: 180..300 (cyan->purple)
    if side == "ipsi":
        h = (tissue_idx * 12) % 60     # within 0..60
        return _hsl_to_rgb(h, S, L)
    if side == "contra":
        h = 180 + (tissue_idx * 24) % 120
        return _hsl_to_rgb(h, S, L)
    return _hsl_to_rgb(120, S, L)


BILATERAL_SCHEMES: dict[str, dict] = {
    "spectral_pairs": {
        "label": "Spectral Pairs (default)",
        "description": "High-contrast tissue colors; ipsi lighter, contra darker.",
        "fn": _bilateral_paired_lightness,
    },
    "ipsi_red_contra_blue": {
        "label": "Ipsi Red / Contra Blue",
        "description": "All ipsi in red shades, all contra in blue shades.",
        "fn": _bilateral_ipsi_red_contra_blue,
    },
    "warm_cool": {
        "label": "Warm / Cool (anatomical)",
        "description": "Ipsi in warm hues (red/orange), contra in cool (blue/purple).",
        "fn": _bilateral_warm_cool,
    },
}

DEFAULT_BILATERAL_SCHEME = "spectral_pairs"


# ---------------------------------------------------------------------------
# Active-scheme state
# ---------------------------------------------------------------------------

@dataclass
class _SchemeState:
    separator: str = DEFAULT_SEPARATOR_SCHEME
    bilateral: str = DEFAULT_BILATERAL_SCHEME

    # Cached separator palette - regenerated on scheme change
    _cache: dict = field(default_factory=dict)


_state = _SchemeState()


def set_active_separator_scheme(name: str) -> None:
    if name not in SEPARATOR_SCHEMES:
        raise ValueError(f"Unknown separator scheme: {name!r}. "
                         f"Available: {list(SEPARATOR_SCHEMES)}")
    _state.separator = name
    _state._cache.clear()


def set_active_bilateral_scheme(name: str) -> None:
    if name not in BILATERAL_SCHEMES:
        raise ValueError(f"Unknown bilateral scheme: {name!r}. "
                         f"Available: {list(BILATERAL_SCHEMES)}")
    _state.bilateral = name
    _state._cache.clear()


def active_separator_scheme() -> str:
    return _state.separator


def active_bilateral_scheme() -> str:
    return _state.bilateral


# ---------------------------------------------------------------------------
# Public color lookups (called from canvas, separator, bilateral, edits)
# ---------------------------------------------------------------------------

# Backward-compat: TISSUE_PALETTE_HEX is still imported by canvas.py.
# Make it a property-like list of the active separator scheme's first 10 hex codes.
class _PaletteHexProxy:
    def __getitem__(self, i):
        sep_fn = SEPARATOR_SCHEMES[_state.separator]["fn"]
        palette = sep_fn(12)
        return rgb_to_hex(palette[i % len(palette)])

    def __iter__(self):
        sep_fn = SEPARATOR_SCHEMES[_state.separator]["fn"]
        return (rgb_to_hex(c) for c in sep_fn(12))

    def __len__(self):
        return 12


TISSUE_PALETTE_HEX = _PaletteHexProxy()


def rgb_for_layer(name: str) -> tuple[int, int, int]:
    """Return the (r, g, b) color tuple for a layer name, using the currently
    active separator and bilateral schemes."""
    base, side = _parse_bilateral_name(name)
    idx = _tissue_number_from_base(base)

    if side is None:
        # Plain tissue layer
        sep_fn = SEPARATOR_SCHEMES[_state.separator]["fn"]
        palette = sep_fn(max(idx + 1, 12))
        return palette[idx % len(palette)]

    # Bilateral pair
    bil_fn = BILATERAL_SCHEMES[_state.bilateral]["fn"]
    return bil_fn(base, side, idx, _state.separator)


def halo_line_color_for_layer(name: str) -> str:
    """LineColor integer (as a decimal string) HALO expects, derived from the
    currently active scheme."""
    r, g, b = rgb_for_layer(name)
    return str(rgb_to_halo_int(r, g, b))


# ---------------------------------------------------------------------------
# Recoloring helper (used by UI when scheme changes mid-session)
# ---------------------------------------------------------------------------

def recolor_annotation_file(af) -> None:
    """Update each layer's LineColor in-place to match the active scheme.
    Call this after set_active_*_scheme() so the in-memory file (and any
    subsequent disk write) reflects the new colors.
    """
    for layer in af.layers:
        layer.line_color = halo_line_color_for_layer(layer.name)
