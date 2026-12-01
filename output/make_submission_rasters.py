"""Submission export (C34) for the manuscript figures that have NO data-driven
generator in this repository. Companion to the `--submission` mode of the
matplotlib generators; both write to output/submission/.

Each figure is converted to TIFF at its NATIVE resolution and never resampled
(see submission_export.export_raster): upscaling would meet the pixel count
without adding detail. Every one of these is below 600 dpi at its print width,
and the script says so. The fix for each is a better source, not this script:

  Fig 1  optical micrographs. The original microscope files are not on disk;
         the only copy is the manuscript raster (940 px wide).
  Fig 4  single-crystal 6H-SiC overlay. Built by make_fig3_wide.py by raster
         surgery on the manuscript image; the spectra are Alex's, not in repo.
  Fig 5  single-crystal Si, first-order peak. An Origin plot; neither the
         spectra nor a generator are in the repo, only the 440 px doc raster.
  Fig 7  C-C bonding region. Made by JLR outside the tracked generators
         (output/fig7_cc_bonding_region.png, 4400 px, git-ignored).
  Fig 8  Ne single-crystal anneal + micrographs + EDX. Assembled by JLR
         (output/fig_8_v2.png, 2106 px, git-ignored); panels b/c come from a
         780 px source.

SOURCES are tried in order. A source under data/figure_sources/ would be part
of the deposit; output/*.png are local (git-ignored) results; "JNM submission/"
is the local submission folder (copies of the manuscript rasters). A figure with
no source on disk is reported as SKIPPED, so a clean clone still runs.

Run from the repo root:  .venv\\Scripts\\python.exe output\\make_submission_rasters.py
"""
import os
import sys

sys.stdout.reconfigure(errors="replace")
from submission_export import export_raster

SOURCES = {
    "Figure_1": ["data/figure_sources/fig_1_micrographs.png",
                 "JNM submission/Figures/Figure_1.png"],
    "Figure_4": ["output/fig_4_single_crystal_wide.png"],
    "Figure_5": ["data/figure_sources/fig_5_single_crystal_si.png",
                 "JNM submission/Figures/Figure_5.png"],
    "Figure_7": ["output/fig7_cc_bonding_region.png"],
    "Figure_8": ["output/fig_8_v2.png"],
}

skipped = []
for key, cands in SOURCES.items():
    src = next((c for c in cands if os.path.exists(c)), None)
    if src is None:
        print(f"[SKIP] {key}: no source on disk (tried {', '.join(cands)})")
        skipped.append(key)
        continue
    print(f"{key} <- {src}")
    export_raster(src, key)

if skipped:
    print(f"\n{len(skipped)} raster figure(s) skipped: {', '.join(skipped)}")
