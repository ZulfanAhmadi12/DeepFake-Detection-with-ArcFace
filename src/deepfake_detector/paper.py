"""Published reference numbers from Norman & Farid (WACV 2026), shared by the report and the app."""

from __future__ import annotations

# Paper, Table 1 rows 16-20 (FaceFusion, trained and evaluated on N frames) and Table 2 row 9
# ("All" generators). Read from the PDF page image, page 4 (plan 003 AC 10).
PAPER_TABLE1: tuple[tuple[int, float, float], ...] = (
    (4000, 0.962, 0.962),
    (3000, 0.961, 0.961),
    (2000, 0.947, 0.950),
    (1000, 0.922, 0.922),
    (500, 0.895, 0.893),
)
PAPER_TABLE2_ALL = (0.949, 0.949)
