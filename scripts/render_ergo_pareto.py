#!/usr/bin/env python3
"""Generate `docs/assets/ergo_agentx_pareto.svg` comparing Amazon Ergo on 16x Trainium2 vs. 8x H200.

Pure Python stdlib (no matplotlib required).
Cost basis: SemiAnalysis InferenceX TCO ($1.22/chip-hr H200 vs $0.58/chip-hr Trainium2; 47.5% ratio).
Formula: M tok / $ = (tok/s/chip * 3600) / price_per_chip_hr / 1e6.
"""

from __future__ import annotations

from html import escape
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "ergo_agentx_pareto.svg"

H200_USD_HR = 1.22
TRN2_USD_HR = 0.58  # 0.58 / 1.22 = 47.54% (SemiAnalysis InferenceX Trn2 vs H200 TCO ratio)


def mtok_per_dollar(tok_s_chip: float, usd_hr: float) -> float:
    return (tok_s_chip * 3600.0) / usd_hr / 1e6


def render_svg() -> str:
    W, H = 920, 540
    pad_l, pad_r, pad_t, pad_b = 88, 36, 86, 92
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    x_max, y_max = 125.0, 28.0

    def px(x: float) -> float:
        return pad_l + (x / x_max) * pw

    def py(y: float) -> float:
        return pad_t + ph - (y / y_max) * ph

    # Data points: (x=P90 tok/s/user, y=M tok/$, tok_s_chip)
    h200_c32 = (50.1, mtok_per_dollar(8551.7, H200_USD_HR), 8551.7)
    h200_c1 = (111.6, mtok_per_dollar(4157.7, H200_USD_HR), 4157.7)

    trn2_main_c32 = (4.1, mtok_per_dollar(1875.0, TRN2_USD_HR), 1875.0)
    trn2_main_c32_band_y = (mtok_per_dollar(1700.0, TRN2_USD_HR), mtok_per_dollar(1950.0, TRN2_USD_HR))
    trn2_main_c32_band_x = (3.8, 4.5)
    trn2_main_c1 = (35.5, mtok_per_dollar(760.0, TRN2_USD_HR), 760.0)

    trn2_meas_c32 = (2.6, mtok_per_dollar(1414.2, TRN2_USD_HR), 1414.2)  # j1048 1h measured
    trn2_meas_c1 = (11.5, mtok_per_dollar(391.9, TRN2_USD_HR), 391.9)   # j1049 1h full (subagent fan-out)

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        'role="img" aria-label="Amazon Ergo AgentX Pareto Curve: 16x Trainium2 vs 8x H200">',
        "<defs>",
        "  <style>",
        "    text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; }",
        "    .title { font-size: 18px; font-weight: 700; fill: #0f172a; }",
        "    .subtitle { font-size: 12.2px; fill: #475569; }",
        "    .axis-title { font-size: 13px; font-weight: 600; fill: #1e293b; }",
        "    .tick { font-size: 11.5px; fill: #475569; }",
        "    .lbl-h200 { font-size: 12px; font-weight: 700; fill: #0f766e; }",
        "    .lbl-trn2 { font-size: 12px; font-weight: 700; fill: #c2410c; }",
        "    .lbl-sub { font-size: 10.8px; fill: #475569; }",
        "    .lbl-meas { font-size: 10.8px; font-weight: 600; fill: #475569; }",
        "    .legend-txt { font-size: 11.8px; fill: #1e293b; }",
        "    .foot { font-size: 10.4px; fill: #64748b; }",
        "  </style>",
        '  <marker id="arrow-up" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto">',
        '    <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#ea580c"/>',
        "  </marker>",
        "</defs>",
        # Card background (explicit light surface for GitHub light & dark mode legibility)
        f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="12" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
        # Header
        '<text x="32" y="36" class="title">Amazon Ergo on AgentX: 16× Trainium2 (Merlin) vs. 8× H200</text>',
        '<text x="32" y="56" class="subtitle">'
        'Total tokens per dollar (SemiAnalysis InferenceX TCO: $0.58/chip-hr Trn2 vs. $1.22/chip-hr H200 = 47.5%) '
        'vs. P90 interactivity (higher &amp; right is better)</text>',
        # Plot area
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>',
    ]

    # Gridlines & ticks
    for y in range(0, 29, 4):
        yy = py(float(y))
        stroke = "#94a3b8" if y == 0 else "#e2e8f0"
        sw = "1.2" if y == 0 else "1"
        parts.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + pw}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="{sw}"/>')
        parts.append(f'<text x="{pad_l - 10}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{y}M</text>')

    for x in range(0, 126, 20):
        xx = px(float(x))
        stroke = "#94a3b8" if x == 0 else "#e2e8f0"
        sw = "1.2" if x == 0 else "1"
        parts.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + ph}" stroke="{stroke}" stroke-width="{sw}"/>')
        parts.append(f'<text x="{xx:.1f}" y="{pad_t + ph + 20}" text-anchor="middle" class="tick">{x}</text>')

    # Axis titles
    parts.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{pad_t + ph + 44}" text-anchor="middle" class="axis-title">'
        "P90 Interactivity (tok/s/user)</text>"
    )
    parts.append(
        f'<text x="24" y="{pad_t + ph / 2:.1f}" text-anchor="middle" class="axis-title" '
        f'transform="rotate(-90 24 {pad_t + ph / 2:.1f})">Total Throughput per Dollar (M tok / $)</text>'
    )

    # H200 Pareto line (C32 -> C1)
    parts.append(
        f'<line data-series="h200" x1="{px(h200_c32[0]):.1f}" y1="{py(h200_c32[1]):.1f}" '
        f'x2="{px(h200_c1[0]):.1f}" y2="{py(h200_c1[1]):.1f}" '
        'stroke="#0f766e" stroke-width="2.8"/>'
    )

    # Trn2 Merlin main est. Pareto line (C32 -> C1 single-stream/900s)
    parts.append(
        f'<line data-series="trn2" x1="{px(trn2_main_c32[0]):.1f}" y1="{py(trn2_main_c32[1]):.1f}" '
        f'x2="{px(trn2_main_c1[0]):.1f}" y2="{py(trn2_main_c1[1]):.1f}" '
        'stroke="#ea580c" stroke-width="2.8" stroke-dasharray="7 4"/>'
    )

    # Trn2 C32 main est. uncertainty band (1,700 - 1,950 tok/s/chip; P90 3.8 - 4.5)
    bx0, bx1 = px(trn2_main_c32_band_x[0]), px(trn2_main_c32_band_x[1])
    by_hi, by_lo = py(trn2_main_c32_band_y[1]), py(trn2_main_c32_band_y[0])
    parts.append(
        f'<line x1="{px(trn2_main_c32[0]):.1f}" y1="{by_hi:.1f}" x2="{px(trn2_main_c32[0]):.1f}" y2="{by_lo:.1f}" '
        'stroke="#ea580c" stroke-width="2" opacity="0.65"/>'
    )
    for yy in (by_hi, by_lo):
        parts.append(
            f'<line x1="{px(trn2_main_c32[0]) - 5:.1f}" y1="{yy:.1f}" '
            f'x2="{px(trn2_main_c32[0]) + 5:.1f}" y2="{yy:.1f}" stroke="#ea580c" stroke-width="2" opacity="0.65"/>'
        )
    parts.append(
        f'<line x1="{bx0:.1f}" y1="{py(trn2_main_c32[1]):.1f}" x2="{bx1:.1f}" y2="{py(trn2_main_c32[1]):.1f}" '
        'stroke="#ea580c" stroke-width="2" opacity="0.65"/>'
    )

    # Progress arrow from j1048 measured C32 -> main est. C32
    parts.append(
        f'<line x1="{px(trn2_meas_c32[0]) + 2:.1f}" y1="{py(trn2_meas_c32[1]) - 8:.1f}" '
        f'x2="{px(trn2_main_c32[0]) - 2:.1f}" y2="{py(trn2_main_c32[1]) + 10:.1f}" '
        'stroke="#ea580c" stroke-width="1.6" stroke-dasharray="3 2" marker-end="url(#arrow-up)"/>'
    )

    # Points: H200 (solid teal squares)
    for x, y, _ in (h200_c32, h200_c1):
        cx, cy = px(x), py(y)
        parts.append(
            f'<rect x="{cx - 5.5:.1f}" y="{cy - 5.5:.1f}" width="11" height="11" rx="2" '
            'fill="#0f766e" stroke="#ffffff" stroke-width="1.8"/>'
        )

    # Points: Trn2 main est. (solid orange circles)
    for x, y, _ in (trn2_main_c32, trn2_main_c1):
        cx, cy = px(x), py(y)
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.2" fill="#ea580c" stroke="#ffffff" stroke-width="1.8"/>')

    # Points: Trn2 measured 1h anchors (hollow slate circles)
    for x, y, _ in (trn2_meas_c32, trn2_meas_c1):
        cx, cy = px(x), py(y)
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.2" fill="#ffffff" stroke="#64748b" stroke-width="2.2"/>')

    # Point annotations (positioned in open quadrants with zero box or line collisions)
    # 1. H200 C32 (placed to the left of the point, clear of legend & teal line)
    hx, hy = px(h200_c32[0]), py(h200_c32[1])
    parts.append(f'<text x="{hx - 14:.1f}" y="{hy - 2:.1f}" text-anchor="end" class="lbl-h200">H200 C32 · 25.2M tok/$</text>')
    parts.append(
        f'<text x="{hx - 14:.1f}" y="{hy + 13:.1f}" text-anchor="end" class="lbl-sub">'
        "50.1 tok/s/user · 8,552 tok/s/chip</text>"
    )

    # 2. H200 C1 (placed cleanly below the square, completely clear of the incoming teal line)
    hx1, hy1 = px(h200_c1[0]), py(h200_c1[1])
    parts.append(f'<text x="{hx1 + 6:.1f}" y="{hy1 + 24:.1f}" text-anchor="end" class="lbl-h200">H200 C1 · 12.3M tok/$</text>')
    parts.append(
        f'<text x="{hx1 + 6:.1f}" y="{hy1 + 39:.1f}" text-anchor="end" class="lbl-sub">'
        "111.6 tok/s/user · 4,158 tok/s/chip</text>"
    )

    # 3. Trn2 main est. C32 (placed cleanly above the orange curve)
    tx32, ty32 = px(trn2_main_c32[0]), py(trn2_main_c32[1])
    parts.append(f'<text x="{tx32 + 12:.1f}" y="{ty32 - 36:.1f}" class="lbl-trn2">Trn2 C32 (main est.) · 11.6M tok/$</text>')
    parts.append(
        f'<text x="{tx32 + 12:.1f}" y="{ty32 - 21:.1f}" class="lbl-sub">'
        "~4.1 tok/s/user · ~1,875 tok/s/chip (band 10.6–12.1M; 46% of H200)</text>"
    )
    parts.append(
        f'<line x1="{tx32 + 4:.1f}" y1="{ty32 - 8:.1f}" x2="{tx32 + 12:.1f}" y2="{ty32 - 18:.1f}" '
        'stroke="#ea580c" stroke-width="1" opacity="0.6"/>'
    )

    # 4. Trn2 measured C32 (j1048, compact 2-line label cleanly below the orange curve & above j1049)
    mx32, my32 = px(trn2_meas_c32[0]), py(trn2_meas_c32[1])
    parts.append(
        f'<text x="{mx32 + 5:.1f}" y="{my32 + 40:.1f}" class="lbl-meas">j1048 C32 · 8.8M tok/$</text>'
    )
    parts.append(
        f'<text x="{mx32 + 5:.1f}" y="{my32 + 55:.1f}" class="lbl-sub">1h · 2.6 usr · 1,414/chip</text>'
    )
    parts.append(
        f'<line x1="{mx32 + 1:.1f}" y1="{my32 + 6:.1f}" x2="{mx32 + 8:.1f}" y2="{my32 + 27:.1f}" '
        'stroke="#64748b" stroke-width="1" opacity="0.65"/>'
    )

    # 5. Trn2 main est. C1 (900s / single-stream, placed cleanly to the right of the point)
    tx1, ty1 = px(trn2_main_c1[0]), py(trn2_main_c1[1])
    parts.append(f'<text x="{tx1 + 14:.1f}" y="{ty1 - 4:.1f}" class="lbl-trn2">Trn2 C1 (main est., 900s) · 4.7M tok/$</text>')
    parts.append(
        f'<text x="{tx1 + 14:.1f}" y="{ty1 + 11:.1f}" class="lbl-sub">'
        "~35.5 tok/s/user · ~760 tok/s/chip (j462: 35.1 usr · 4.6M; 38% of H200)</text>"
    )

    # 6. Trn2 measured C1 (j1049, 1h full with subagent fan-out, placed below-right in bottom empty band)
    mx1, my1 = px(trn2_meas_c1[0]), py(trn2_meas_c1[1])
    parts.append(
        f'<text x="{mx1 + 12:.1f}" y="{my1 + 4:.1f}" class="lbl-meas">'
        "j1049 C1 (1h subagents, #103) · 2.4M tok/$ (11.5 usr · 392/chip)</text>"
    )

    # Legend box (upper-right open quadrant)
    lx, ly, lw, lh = 614, 98, 258, 86
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')
    parts.append(f'<line x1="{lx + 14}" y1="{ly + 22}" x2="{lx + 40}" y2="{ly + 22}" stroke="#0f766e" stroke-width="2.6"/>')
    parts.append(f'<rect x="{lx + 22}" y="{ly + 17}" width="10" height="10" rx="2" fill="#0f766e"/>')
    parts.append(f'<text x="{lx + 48}" y="{ly + 26}" class="legend-txt">8× H200 (vLLM MXFP4 · FP8 KV)</text>')
    parts.append(
        f'<line x1="{lx + 14}" y1="{ly + 46}" x2="{lx + 40}" y2="{ly + 46}" '
        'stroke="#ea580c" stroke-width="2.6" stroke-dasharray="6 3"/>'
    )
    parts.append(f'<circle cx="{lx + 27}" cy="{ly + 46}" r="5" fill="#ea580c"/>')
    parts.append(f'<text x="{lx + 48}" y="{ly + 50}" class="legend-txt">16× Trn2 (Merlin main est.)</text>')
    parts.append(f'<circle cx="{lx + 27}" cy="{ly + 69}" r="4.8" fill="#ffffff" stroke="#64748b" stroke-width="2"/>')
    parts.append(f'<text x="{lx + 48}" y="{ly + 73}" class="legend-txt">16× Trn2 (measured 1h anchors)</text>')

    # Footer notes
    parts.append(
        f'<text x="32" y="{H - 26}" class="foot">'
        + escape(
            "Notes: H200 points are short-window runs (24 reqs at C1, 194 reqs at C32); Trn2 C32 main est. is "
            "anchored to 1h j1048 (x0.917 refit) with merged #98 slab v3, #102 pipelined prefill MoE, and #108 pg=16."
        )
        + "</text>"
    )
    parts.append(
        f'<text x="32" y="{H - 11}" class="foot">'
        + escape(
            "Trn2 C1 1h full-hour P90 drops to 11.5 under concurrent subagent fan-out (56% plain decode; tracked in #103). "
            "Regenerate via: python3 scripts/render_ergo_pareto.py"
        )
        + "</text>"
    )

    parts.append("</svg>\n")
    return "\n".join(parts)


def main() -> int:
    svg = render_svg()
    ET.fromstring(svg)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(svg, encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)} ({len(svg)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
