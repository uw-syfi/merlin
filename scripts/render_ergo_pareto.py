#!/usr/bin/env python3
"""Generate `docs/assets/ergo_agentx_pareto.svg` comparing Amazon Ergo on 16x Trn2 vs. 8x H200.

Pure Python stdlib (no external plotting libraries).
Cost basis: SemiAnalysis InferenceX TCO ($0.58/chip-hr Trn2 vs. $1.22/chip-hr H200; 47.5% ratio).
"""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "ergo_agentx_pareto.svg"

H200_USD_HR = 1.22
TRN2_USD_HR = 0.58


def mtok_per_dollar(tok_s_chip: float, usd_hr: float) -> float:
    return (tok_s_chip * 3600.0) / usd_hr / 1e6


def render_svg() -> str:
    W, H = 820, 460
    pad_l, pad_r, pad_t, pad_b = 82, 32, 54, 62
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    x_max, y_max = 125.0, 28.0

    def px(x: float) -> float:
        return pad_l + (x / x_max) * pw

    def py(y: float) -> float:
        return pad_t + ph - (y / y_max) * ph

    h200_c32 = (50.1, mtok_per_dollar(8551.7, H200_USD_HR))
    h200_c1 = (111.6, mtok_per_dollar(4157.7, H200_USD_HR))
    trn2_c32 = (4.1, mtok_per_dollar(1875.0, TRN2_USD_HR))
    trn2_c1 = (35.5, mtok_per_dollar(760.0, TRN2_USD_HR))

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        'role="img" aria-label="Amazon Ergo on AgentX: 16x Trn2 vs 8x H200">',
        "<defs>",
        "  <style>",
        "    text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; }",
        "    .title { font-size: 17px; font-weight: 700; fill: #0f172a; }",
        "    .axis-title { font-size: 13px; font-weight: 600; fill: #1e293b; }",
        "    .tick { font-size: 11.5px; fill: #475569; }",
        "    .lbl-h200 { font-size: 12px; font-weight: 600; fill: #0f766e; }",
        "    .lbl-trn2 { font-size: 12px; font-weight: 600; fill: #c2410c; }",
        "    .legend-txt { font-size: 12.5px; font-weight: 600; fill: #1e293b; }",
        "  </style>",
        "</defs>",
        f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
        '<text x="32" y="34" class="title">Amazon Ergo on AgentX</text>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>',
    ]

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

    parts.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{pad_t + ph + 44}" text-anchor="middle" class="axis-title">'
        "Interactivity (tok/s/user)</text>"
    )
    parts.append(
        f'<text x="24" y="{pad_t + ph / 2:.1f}" text-anchor="middle" class="axis-title" '
        f'transform="rotate(-90 24 {pad_t + ph / 2:.1f})">Tokens per Dollar (M tok / $)</text>'
    )

    # 8x H200 line
    parts.append(
        f'<line data-series="h200" x1="{px(h200_c32[0]):.1f}" y1="{py(h200_c32[1]):.1f}" '
        f'x2="{px(h200_c1[0]):.1f}" y2="{py(h200_c1[1]):.1f}" stroke="#0f766e" stroke-width="2.8"/>'
    )
    # 16x Trn2 line
    parts.append(
        f'<line data-series="trn2" x1="{px(trn2_c32[0]):.1f}" y1="{py(trn2_c32[1]):.1f}" '
        f'x2="{px(trn2_c1[0]):.1f}" y2="{py(trn2_c1[1]):.1f}" stroke="#ea580c" stroke-width="2.8"/>'
    )

    # Markers
    for x, y in (h200_c32, h200_c1):
        cx, cy = px(x), py(y)
        parts.append(
            f'<rect x="{cx - 5.5:.1f}" y="{cy - 5.5:.1f}" width="11" height="11" rx="2" '
            'fill="#0f766e" stroke="#ffffff" stroke-width="1.8"/>'
        )
    for x, y in (trn2_c32, trn2_c1):
        cx, cy = px(x), py(y)
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="#ea580c" stroke="#ffffff" stroke-width="1.8"/>')

    # Clean point labels
    parts.append(f'<text x="{px(h200_c32[0]) - 12:.1f}" y="{py(h200_c32[1]) + 4:.1f}" text-anchor="end" class="lbl-h200">C32 (25.2M)</text>')
    parts.append(f'<text x="{px(h200_c1[0]) + 4:.1f}" y="{py(h200_c1[1]) + 22:.1f}" text-anchor="end" class="lbl-h200">C1 (12.3M)</text>')
    parts.append(f'<text x="{px(trn2_c32[0]) + 12:.1f}" y="{py(trn2_c32[1]) - 10:.1f}" class="lbl-trn2">C32 (11.6M)</text>')
    parts.append(f'<text x="{px(trn2_c1[0]) + 12:.1f}" y="{py(trn2_c1[1]) + 4:.1f}" class="lbl-trn2">C1 (4.7M)</text>')

    # Compact 2-line legend
    lx, ly, lw, lh = 640, 68, 134, 62
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')
    parts.append(f'<line x1="{lx + 14}" y1="{ly + 21}" x2="{lx + 40}" y2="{ly + 21}" stroke="#0f766e" stroke-width="2.6"/>')
    parts.append(f'<rect x="{lx + 22}" y="{ly + 16}" width="10" height="10" rx="2" fill="#0f766e"/>')
    parts.append(f'<text x="{lx + 48}" y="{ly + 25}" class="legend-txt">8x H200</text>')
    parts.append(f'<line x1="{lx + 14}" y1="{ly + 44}" x2="{lx + 40}" y2="{ly + 44}" stroke="#ea580c" stroke-width="2.6"/>')
    parts.append(f'<circle cx="{lx + 27}" cy="{ly + 44}" r="5" fill="#ea580c"/>')
    parts.append(f'<text x="{lx + 48}" y="{ly + 48}" class="legend-txt">16x Trn2</text>')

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
