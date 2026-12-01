"""Submission-resolution export for J. Nucl. Mater. (ticket C34).

The published figure PNGs in output/ stay exactly as they are (decision 9:
published rasters are never redesigned in place). This module writes a SEPARATE
set, under output/submission/, at print resolution:

    Figure_<N>.tiff     600 dpi at the final print width, RGB, LZW-compressed
    Figure_<N>.pdf      vector (matplotlib figures only), TrueType fonts embedded
                        (pdf.fonttype 42)

N is the TRUE manuscript numbering (1-11, SM1-SM7).

HOW A GENERATOR USES IT. Each figure generator keeps its normal behaviour. Run
with `--submission`, it builds the same figure (same figsize, layout and fonts,
so the export is the published figure at a higher dpi, not a redesign), applies
the submission-only label fixes, and hands the figure to `export_fig` instead of
writing its normal PNG. CSV side outputs are still written and are
byte-identical to a normal run, because the fits and values are unchanged.

PRINT WIDTH. JNM: single column 90 mm, full width 190 mm. The tight bounding box
of each figure is rendered at whatever dpi makes it exactly
round(width_mm / 25.4 * 600) pixels wide, and the TIFF is tagged 600 dpi, so
its physical size is the print width. Font sizes in print therefore scale with
(print width / figure width), the same as when the PNG is placed in the doc.

RASTER-ONLY FIGURES (no data-driven generator in this repo) go through
`export_raster`, which converts at NATIVE resolution and never resamples:
upscaling adds pixels, not detail. The TIFF is tagged with its honest effective
dpi at the print width, and the shortfall is reported.
"""
import io
import os
import sys

import matplotlib
from PIL import Image

SUBMISSION = "--submission" in sys.argv

SUB_DIR = os.path.join("output", "submission")
PRINT_DPI = 600
FULL_MM, SINGLE_MM = 190.0, 90.0

# Final print width per figure, from the manuscript layout. Everything placed at
# 13-16 cm in the doc is full width. Single column: Fig 5 (9.9 cm in the doc,
# one small panel) and the tall supplementary stacks SM.1-SM.5, which at full
# width would be taller than a page.
WIDTH_MM = {f"Figure_{n}": FULL_MM for n in range(1, 12)}
WIDTH_MM["Figure_5"] = SINGLE_MM
WIDTH_MM.update({f"Figure_SM{n}": SINGLE_MM for n in range(1, 6)})
WIDTH_MM.update({"Figure_SM6": FULL_MM, "Figure_SM7": FULL_MM})


def target_px(key):
    return int(round(WIDTH_MM[key] / 25.4 * PRINT_DPI))


def _flatten(img):
    """RGBA/P/L -> RGB over white (TIFF for print carries no alpha)."""
    if img.mode == "RGB":
        return img
    img = img.convert("RGBA")
    bg = Image.new("RGB", img.size, "white")
    bg.paste(img, mask=img.split()[3])
    return bg


def _save_tiff(img, key, dpi):
    os.makedirs(SUB_DIR, exist_ok=True)
    p = os.path.join(SUB_DIR, f"{key}.tiff")
    _flatten(img).save(p, format="TIFF", compression="tiff_lzw",
                       dpi=(dpi, dpi))
    return p


def export_fig(fig, key):
    """Write Figure_<key>.tiff (600 dpi at print width) + .pdf (vector)."""
    want = target_px(key)
    dpi = 300.0
    img = None
    # the tight bbox in inches moves very slightly with dpi (text extents), so
    # solve the dpi in a few passes; any residual pixel is padded/cropped in
    # white at the right edge, which moves nothing that is drawn
    for _ in range(4):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
        buf.seek(0)
        img = Image.open(buf)
        img.load()
        if img.width == want:
            break
        dpi *= want / img.width
    img = _flatten(img)
    if img.width != want:
        canvas = Image.new("RGB", (want, img.height), "white")
        canvas.paste(img.crop((0, 0, min(want, img.width), img.height)), (0, 0))
        img = canvas
    p_tif = _save_tiff(img, key, PRINT_DPI)
    p_pdf = os.path.join(SUB_DIR, f"{key}.pdf")
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(p_pdf, format="pdf", bbox_inches="tight",
                    metadata={"CreationDate": None})
    print(f"[SUB] {p_tif}   {img.width} x {img.height} px @ {PRINT_DPI} dpi "
          f"({WIDTH_MM[key]:.0f} mm)  + {os.path.basename(p_pdf)}")
    return img.size


def export_raster(src, key):
    """Convert a raster-only figure at native resolution (no resampling)."""
    img = Image.open(src) if isinstance(src, str) else src
    img.load()
    eff = img.width / (WIDTH_MM[key] / 25.4)
    p = _save_tiff(img, key, round(eff))
    short = "" if eff >= PRINT_DPI else (
        f"  BELOW SPEC: needs {target_px(key)} px for {PRINT_DPI} dpi")
    print(f"[SUB] {p}   {img.width} x {img.height} px = {eff:.0f} dpi at "
          f"{WIDTH_MM[key]:.0f} mm (native, not resampled){short}")
    return img.size
