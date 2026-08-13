from __future__ import annotations

from collections import defaultdict
import csv
import html
import json
import math
from pathlib import Path
from typing import Iterable


def write_records(records: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for record in records for key in record})
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow(record)


def _color(index: int) -> str:
    palette = ["#2563eb", "#dc2626", "#059669", "#7c3aed", "#ea580c", "#0891b2", "#4b5563"]
    return palette[index % len(palette)]


def line_plot_svg(
    series: dict[str, list[tuple[float, float]]],
    path: Path,
    title: str,
    x_label: str,
    y_label: str,
    width: int = 900,
    height: int = 520,
) -> None:
    all_points = [point for points in series.values() for point in points if all(math.isfinite(v) for v in point)]
    if not all_points:
        return
    x_values = [p[0] for p in all_points]
    y_values = [p[1] for p in all_points]
    xmin, xmax = min(x_values), max(x_values)
    ymin, ymax = min(y_values), max(y_values)
    if xmin == xmax:
        xmin, xmax = xmin - 0.5, xmax + 0.5
    if ymin == ymax:
        ymin, ymax = ymin - 0.5, ymax + 0.5
    ypad = 0.08 * (ymax - ymin)
    ymin, ymax = ymin - ypad, ymax + ypad
    left, right, top, bottom = 90, 30, 60, 75
    pw, ph = width - left - right, height - top - bottom

    def sx(x: float) -> float:
        return left + (x - xmin) / (xmax - xmin) * pw

    def sy(y: float) -> float:
        return top + (ymax - y) / (ymax - ymin) * ph

    chunks = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="30" text-anchor="middle" font-family="sans-serif" font-size="20">{html.escape(title)}</text>',
    ]
    for tick in range(6):
        tx = xmin + tick * (xmax - xmin) / 5
        px = sx(tx)
        chunks.append(f'<line x1="{px:.2f}" y1="{top}" x2="{px:.2f}" y2="{top+ph}" stroke="#e5e7eb"/>')
        chunks.append(f'<text x="{px:.2f}" y="{top+ph+24}" text-anchor="middle" font-family="sans-serif" font-size="12">{tx:.3g}</text>')
        ty = ymin + tick * (ymax - ymin) / 5
        py = sy(ty)
        chunks.append(f'<line x1="{left}" y1="{py:.2f}" x2="{left+pw}" y2="{py:.2f}" stroke="#e5e7eb"/>')
        chunks.append(f'<text x="{left-12}" y="{py+4:.2f}" text-anchor="end" font-family="sans-serif" font-size="12">{ty:.3g}</text>')
    chunks.extend(
        [
            f'<line x1="{left}" y1="{top+ph}" x2="{left+pw}" y2="{top+ph}" stroke="#111827"/>',
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+ph}" stroke="#111827"/>',
            f'<text x="{left+pw/2}" y="{height-18}" text-anchor="middle" font-family="sans-serif" font-size="14">{html.escape(x_label)}</text>',
            f'<text transform="translate(22 {top+ph/2}) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="14">{html.escape(y_label)}</text>',
        ]
    )
    for idx, (label, points) in enumerate(sorted(series.items())):
        points = sorted((x, y) for x, y in points if math.isfinite(x) and math.isfinite(y))
        if not points:
            continue
        color = _color(idx)
        polyline = " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in points)
        chunks.append(f'<polyline points="{polyline}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for x, y in points:
            chunks.append(f'<circle cx="{sx(x):.2f}" cy="{sy(y):.2f}" r="4" fill="{color}"/>')
        ly = top + 18 * idx
        chunks.append(f'<line x1="{left+12}" y1="{ly}" x2="{left+34}" y2="{ly}" stroke="{color}" stroke-width="3"/>')
        chunks.append(f'<text x="{left+40}" y="{ly+4}" font-family="sans-serif" font-size="12">{html.escape(label)}</text>')
    chunks.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(chunks), encoding="utf-8")


def build_figures(records: list[dict[str, object]], figure_dir: Path) -> list[Path]:
    figure_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    budget: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in records:
        if row.get("experiment") == "budget_curve" and row.get("status") == "optimal":
            budget[str(row.get("instance_group", row.get("instance", "instance")))].append((float(row["delta"]), float(row["objective"])))
    if budget:
        path = figure_dir / "budget_cost.svg"
        line_plot_svg(budget, path, "Optimal cost versus shared-edge budget", "delta", "optimal multiplicity cost")
        outputs.append(path)

    compression: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in records:
        if row.get("experiment") == "mds_compression":
            compression["rank saved"].append((float(row["t"]), float(row["rank_saved"])))
            compression["columns saved"].append((float(row["t"]), float(row["columns_saved"])))
    if compression:
        path = figure_dir / "mds_savings.svg"
        line_plot_svg(compression, path, "MDS compression savings", "unused capacity t", "saved dimensions")
        outputs.append(path)

    source: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in records:
        if row.get("experiment") == "source_defect":
            source["exact sigma_pi"].append((float(row["trial"]), float(row["sigma_pi"])))
            source["greedy source lines"].append((float(row["trial"]), float(row["greedy_sources"])))
    if source:
        path = figure_dir / "source_defect.svg"
        line_plot_svg(source, path, "Minimum-source initialization on tiny instances", "trial", "source lines")
        outputs.append(path)

    scaling: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in records:
        if row.get("experiment") == "r2_scaling" and row.get("runtime_seconds") not in (None, ""):
            scaling[str(row["method"])].append((float(row["m"]), float(row["runtime_seconds"])))
    if scaling:
        path = figure_dir / "r2_scaling.svg"
        line_plot_svg(scaling, path, "r=2 reference-formulation scaling", "edges m", "wall time (seconds)")
        outputs.append(path)
    return outputs


def build_html_report(records: list[dict[str, object]], summary: dict[str, object], figures: Iterable[Path], path: Path) -> None:
    by_experiment: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in records:
        by_experiment[str(record.get("experiment", "unknown"))].append(record)
    sections: list[str] = []
    for name, rows in sorted(by_experiment.items()):
        fields = sorted({key for row in rows for key in row})
        head = "".join(f"<th>{html.escape(field)}</th>" for field in fields)
        body_rows = []
        for row in rows[:200]:
            body_rows.append("<tr>" + "".join(f"<td>{html.escape(str(row.get(field, '')))}</td>" for field in fields) + "</tr>")
        sections.append(f"<h2>{html.escape(name)}</h2><div class='table-wrap'><table><thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table></div>")
    figure_html = "".join(f"<figure><img src='{html.escape(str(fig.relative_to(path.parent)).replace('\\', '/'))}'><figcaption>{html.escape(fig.stem)}</figcaption></figure>" for fig in figures)
    document = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>k-spanning experiments</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1280px;margin:auto;padding:28px;color:#172033;background:#f8fafc}}
h1,h2{{color:#0f172a}} .card{{background:white;border:1px solid #dbe2ea;border-radius:12px;padding:20px;margin:18px 0}}
table{{border-collapse:collapse;font-size:12px;background:white}} th,td{{border:1px solid #dbe2ea;padding:6px 8px;text-align:right;white-space:nowrap}} th{{background:#eef2ff}}
.table-wrap{{overflow:auto;max-height:520px}} figure{{background:white;border:1px solid #dbe2ea;border-radius:12px;padding:12px}} img{{max-width:100%}} code,pre{{background:#eef2f7;padding:2px 5px;border-radius:4px}}
</style></head><body>
<h1>Bounded-overlap spanning-tree experiments</h1>
<div class="card"><h2>Run summary</h2><pre>{html.escape(json.dumps(summary, ensure_ascii=False, indent=2))}</pre></div>
<div class="card"><h2>Figures</h2>{figure_html or '<p>No plottable records were produced.</p>'}</div>
{''.join(f'<div class="card">{section}</div>' for section in sections)}
</body></html>"""
    path.write_text(document, encoding="utf-8")

