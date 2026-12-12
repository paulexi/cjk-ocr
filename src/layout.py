"""Pure layout logic: orientation, reading order, tables, Markdown. No OCR engine imports."""
from __future__ import annotations

import csv
import io
import math
import statistics
import unicodedata
from dataclasses import dataclass, field


@dataclass
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str = ""
    score: float = 1.0
    line_h: float | None = None   # true text height of a rotated box (None: use bbox height)

    @property
    def w(self): return self.x1 - self.x0

    @property
    def h(self):
        return self.line_h if self.line_h is not None else self.y1 - self.y0

    @property
    def cx(self): return (self.x0 + self.x1) / 2

    @property
    def cy(self): return (self.y0 + self.y1) / 2


@dataclass
class Row:
    cells: list[str]
    boxes: list[Box] = field(default_factory=list)
    y: float = 0.0
    h: float = 0.0
    spans: list[tuple[float, float]] = field(default_factory=list)  # x-extent of each cell


def quad_to_box(quad, text="", score=1.0) -> Box:
    """Axis-aligned box of a detection quad (tl, tr, br, bl), keeping the quad's own height:
    on a slightly rotated page the bbox of a full-width line is much taller than the text."""
    xs = [p[0] for p in quad]
    ys = [p[1] for p in quad]
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = [(float(p[0]), float(p[1])) for p in quad]
    line_h = (math.hypot(x3 - x0, y3 - y0) + math.hypot(x2 - x1, y2 - y1)) / 2
    return Box(min(xs), min(ys), max(xs), max(ys), text, float(score), line_h=line_h)


def is_vertical(sizes: list[tuple[float, float]]) -> bool:
    """sizes = [(w, h)] of detected text regions. Vertical if most regions are tall."""
    if not sizes:
        return False
    tall = sum(1 for w, h in sizes if h > 1.5 * w)
    wide = sum(1 for w, h in sizes if w > 1.5 * h)
    return tall > wide and tall > len(sizes) / 2


def skew_angle(quads) -> float:
    """Median angle (radians) of the top edge of wide text regions."""
    angles = []
    for q in quads:
        (x0, y0), (x1, y1) = q[0], q[1]
        dx, dy = x1 - x0, y1 - y0
        if dx > 0 and abs(dx) > 3 * abs(dy) + 1:
            angles.append(math.atan2(dy, dx))
    return statistics.median(angles) if angles else 0.0


def is_cjk(c: str) -> bool:
    o = ord(c)
    return (0x3000 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF or 0xFF00 <= o <= 0xFFEF
            or 0x20000 <= o <= 0x3FFFF)


def join_text(a: str, b: str) -> str:
    if not a:
        return b
    if not b:
        return a
    if is_cjk(a[-1]) or is_cjk(b[0]):
        return a + b
    return a + " " + b


def group_rows(boxes: list[Box], angle: float = 0.0) -> list[Row]:
    """Group horizontal text boxes into rows (top->bottom), cells left->right.

    Rows are formed from normal-sized boxes first; tiny boxes (a lone "。" or "、" at the start
    of a line) are attached afterwards to the nearest row, so they cannot glue two lines together.
    """
    if not boxes:
        return []
    ca, sa = math.cos(-angle), math.sin(-angle)

    def rot(b):  # deskewed centre
        return (b.cx * ca - b.cy * sa, b.cx * sa + b.cy * ca)

    med_h = statistics.median(b.h for b in boxes)
    items = sorted(((rot(b), b) for b in boxes), key=lambda t: t[0][1])
    big = [t for t in items if t[1].h >= 0.6 * med_h]
    small = [t for t in items if t[1].h < 0.6 * med_h]
    rows: list[list[tuple]] = []
    for (rx, ry), b in big:
        if rows:
            last = rows[-1]
            ref_y = statistics.median(t[0][1] for t in last)
            ref_h = statistics.median(t[1].h for t in last)
            if abs(ry - ref_y) <= 0.5 * min(ref_h, b.h) + 0.15 * max(ref_h, b.h):
                last.append(((rx, ry), b))
                continue
        rows.append([((rx, ry), b)])
    for (rx, ry), b in small:
        best, dist = None, None
        for r in rows:
            ref_y = statistics.median(t[0][1] for t in r)
            ref_h = statistics.median(t[1].h for t in r)
            # a punctuation mark sits in the lower half of its line
            d = min(abs(ry - ref_y), abs(ry - (ref_y + 0.25 * ref_h)))
            if dist is None or d < dist:
                best, dist = r, d
        if best is not None and dist <= 0.75 * med_h:
            best.append(((rx, ry), b))
        else:
            rows.append([((rx, ry), b)])
    rows.sort(key=lambda r: statistics.median(t[0][1] for t in r))

    out = []
    for r in rows:
        r.sort(key=lambda t: t[0][0])
        h = statistics.median(t[1].h for t in r)
        cells, spans = [], []
        for (rx, ry), b in r:
            cells.append(b.text)
            spans.append((rx - b.w / 2, rx + b.w / 2))
        out.append(Row(cells=cells, boxes=[t[1] for t in r],
                       y=statistics.mean(t[0][1] for t in r), h=h, spans=spans))
    return out


def group_columns(quads, texts, scores=None) -> list[Row]:
    """Vertical text: group detected columns into Rows (right->left), cells top->bottom.

    The page is turned 90 degrees, (x, y) -> (y, -x), so that columns become lines and
    group_rows does the work. Each column keeps its true width (the quad's short side) and the
    page skew is measured on the columns' long edges: on a slightly rotated scan the axis-aligned
    boxes of neighbouring columns overlap.
    """
    boxes, angles = [], []
    for i, q in enumerate(quads):
        p = [(float(y), -float(x)) for x, y in q]
        e = [math.hypot(p[(k + 1) % 4][0] - p[k][0], p[(k + 1) % 4][1] - p[k][1]) for k in range(4)]
        long_first = e[0] + e[2] >= e[1] + e[3]
        width = (e[1] + e[3]) / 2 if long_first else (e[0] + e[2]) / 2
        a, b = (p[0], p[1]) if long_first else (p[1], p[2])
        dx, dy = b[0] - a[0], b[1] - a[1]
        if dx < 0:
            dx, dy = -dx, -dy
        if dx > 3 * abs(dy):
            angles.append(math.atan2(dy, dx))
        xs, ys = [t[0] for t in p], [t[1] for t in p]
        boxes.append(Box(min(xs), min(ys), max(xs), max(ys), texts[i],
                         float(scores[i]) if scores is not None else 1.0, line_h=width))
    angle = statistics.median(angles) if angles else 0.0
    return group_rows(boxes, angle)


def columns_text(cols: list[Row]) -> str:
    """One line per column; a wide gap between columns starts a new paragraph."""
    breaks = paragraph_breaks(cols)
    lines = []
    for i, c in enumerate(cols):
        if i in breaks:
            lines.append("")
        s = ""
        for cell in c.cells:
            s = join_text(s, cell)
        lines.append(s)
    return "\n".join(lines)


def row_text(row: Row) -> str:
    """Boxes separated by a wide gap are joined with a tab, close ones directly."""
    s = ""
    for i, cell in enumerate(row.cells):
        if i and row.spans[i][0] - row.spans[i - 1][1] > 0.6 * row.h:
            s += "\t" + cell
        else:
            s = join_text(s, cell)
    return s


# ---------------------------------------------------------------- tables

@dataclass
class Table:
    start: int            # first row index (inclusive)
    end: int              # last row index (exclusive)
    grid: list[list[str]]

    def csv(self) -> str:
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        for r in self.grid:
            w.writerow(r)
        return buf.getvalue()


MIN_TABLE_ROWS = 3
MIN_TABLE_COLS = 3


def _bands(spans_rows: list[list[tuple[float, float]]]) -> list[tuple[float, float]]:
    """Merge x-intervals into column bands; a small overlap (< 30% of the narrower interval)
    does not merge two columns, since adjacent cells often touch on dense tables."""
    ivs = sorted(s for spans in spans_rows for s in spans)
    bands: list[list[float]] = []
    for a, b in ivs:
        if bands:
            ba, bb = bands[-1]
            ov = min(b, bb) - max(a, ba)
            if ov > 0.3 * min(b - a, bb - ba):
                bands[-1][1] = max(bb, b)
                continue
        bands.append([a, b])
    return [tuple(x) for x in bands]


def _assign(span, bands) -> int:
    best, best_ov = 0, -1e9
    for i, (a, b) in enumerate(bands):
        ov = min(span[1], b) - max(span[0], a)
        if ov <= 0:
            ov = -min(abs(span[0] - b), abs(span[1] - a))
        if ov > best_ov:
            best, best_ov = i, ov
    return best


def _build_table(rows: list[Row], start: int, end: int) -> Table | None:
    block = rows[start:end]
    counts = [len(r.cells) for r in block]
    full = max(counts)
    # column bands from the rows that have the most cells (spanning headers don't merge columns)
    ref = [r.spans for r in block if len(r.cells) >= full - (1 if full > 4 else 0)]
    bands = _bands(ref)
    if len(bands) < MIN_TABLE_COLS:
        return None
    grid = []
    for r in block:
        line = [""] * len(bands)
        for cell, span in zip(r.cells, r.spans):
            i = _assign(span, bands)
            line[i] = join_text(line[i], cell)
        grid.append(line)
    return Table(start=start, end=end, grid=grid)


def find_tables(rows: list[Row]) -> list[Table]:
    """Runs of >= MIN_TABLE_ROWS consecutive rows with >= MIN_TABLE_COLS cells."""
    tables, i = [], 0
    while i < len(rows):
        if len(rows[i].cells) >= MIN_TABLE_COLS:
            j = i
            # allow single rows with fewer cells (empty cells) inside a run
            while j < len(rows) and (len(rows[j].cells) >= MIN_TABLE_COLS or (
                    len(rows[j].cells) >= 2 and j + 1 < len(rows)
                    and len(rows[j + 1].cells) >= MIN_TABLE_COLS)):
                j += 1
            if j - i >= MIN_TABLE_ROWS:
                t = _build_table(rows, i, j)
                if t:
                    tables.append(t)
                    i = j
                    continue
            i = max(j, i + 1)
        else:
            i += 1
    return tables


# ---------------------------------------------------------------- output text

def paragraph_breaks(rows: list[Row]) -> set[int]:
    """Row indices that start a new paragraph (large vertical gap)."""
    if len(rows) < 3:
        return set()
    gaps = [rows[i + 1].y - rows[i].y for i in range(len(rows) - 1)]
    typical = statistics.median(gaps)
    return {i + 1 for i, g in enumerate(gaps) if g > 1.6 * typical}


def rows_to_text(rows: list[Row]) -> str:
    breaks = paragraph_breaks(rows)
    lines = []
    for i, r in enumerate(rows):
        if i in breaks:
            lines.append("")
        lines.append(row_text(r))
    return "\n".join(lines)


def _md_cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ").strip()


def rows_to_markdown(rows: list[Row], tables: list[Table]) -> str:
    by_start = {t.start: t for t in tables}
    breaks = paragraph_breaks(rows)
    out, i = [], 0
    while i < len(rows):
        if i in by_start:
            t = by_start[i]
            if out and out[-1] != "":
                out.append("")
            hdr = t.grid[0]
            out.append("| " + " | ".join(_md_cell(c) for c in hdr) + " |")
            out.append("|" + "---|" * len(hdr))
            for r in t.grid[1:]:
                out.append("| " + " | ".join(_md_cell(c) for c in r) + " |")
            out.append("")
            i = t.end
            continue
        if i in breaks and out and out[-1] != "":
            out.append("")
        out.append(row_text(rows[i]).replace("\t", " "))
        i += 1
    return "\n".join(out).strip() + "\n"


def columns_to_markdown(paragraphs: list[str]) -> str:
    """Vertical text: each paragraph's columns are one continuous run of text."""
    out = []
    for p in paragraphs:
        s = ""
        for line in p.split("\n"):
            s = join_text(s, line.strip())
        if s:
            out.append(s)
    return "\n\n".join(out) + "\n"


def nfkc_compact(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    return "".join(c for c in s if not c.isspace())
