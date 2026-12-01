"""Extract continental flood depth-damage curves from Huizinga et al. (2017) JRC PDF.

Uses pdfplumber (free, offline). Records exact table numbers and PDF/document page
numbers. Only extracted numeric tables are marked SOURCED; missing continent/sector
combinations (e.g. Africa commerce, Oceania industry, Europe numeric tables) remain
labeled ASSUMPTION.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import pdfplumber
import yaml

from src.config import CONFIGS_DIR

# Map JRC Table 3-1..3-13 metadata -> (region, building_type)
JRC_BUILDING_TABLES: dict[str, tuple[str, str]] = {
    "Table 3-1": ("Africa", "residential"),
    "Table 3-2": ("Asia", "residential"),
    "Table 3-3": ("Oceania", "residential"),
    "Table 3-4": ("North America", "residential"),
    "Table 3-5": ("South America", "residential"),
    "Table 3-6": ("Asia", "commercial"),
    "Table 3-7": ("Oceania", "commercial"),
    "Table 3-8": ("North America", "commercial"),
    "Table 3-9": ("South America", "commercial"),
    "Table 3-10": ("Africa", "industrial"),
    "Table 3-11": ("Asia", "industrial"),
    "Table 3-12": ("North America", "industrial"),
    "Table 3-13": ("South America", "industrial"),
}

_TABLE_HDR_RE = re.compile(r"(Table 3-\d+):?\s*([^\n]+)")


def parse_jrc_depth_damage_tables(pdf_path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Parse JRC Tables 3-1 through 3-13 from ``global_flood_depth-damage_functions__10042017.pdf``."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"JRC PDF not found: {pdf_path}")

    curves: dict[str, dict[str, dict[str, Any]]] = {}
    with pdfplumber.open(pdf_path) as pdf:
        # Tables 3-1..3-13 appear on PDF pages 16..35 (1-indexed)
        for pno in range(15, min(36, len(pdf.pages)) + 1):
            page = pdf.pages[pno - 1]
            txt = page.extract_text() or ""
            tables = page.extract_tables()
            if not tables:
                continue

            for m in _TABLE_HDR_RE.finditer(txt):
                tid = m.group(1).strip()
                if tid not in JRC_BUILDING_TABLES:
                    continue
                region, btype = JRC_BUILDING_TABLES[tid]
                title = f"{tid}: {m.group(2).strip()}"

                # Find matching 2-column (Water depth, Damage factor) table on this page
                chosen_tbl = tables[-1]
                depths: list[float] = []
                ratios: list[float] = []
                for row in chosen_tbl[1:]:
                    if not row or len(row) < 2 or row[0] is None or row[1] is None:
                        continue
                    try:
                        d = float(str(row[0]).strip())
                        r = float(str(row[1]).strip())
                    except ValueError:
                        continue
                    depths.append(d)
                    ratios.append(r)

                if depths:
                    curves.setdefault(region, {})[btype] = {
                        "status": "SOURCED",
                        "table_name": title,
                        "pdf_page": pno,
                        "doc_page": pno - 4,
                        "depths_m": depths,
                        "damage_ratio": ratios,
                    }

    return curves


def build_depth_damage_yaml(sourced_curves: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """Assemble configs/depth_damage.yaml with SOURCED curves + explicit ASSUMPTION fallbacks."""
    # Add explicit ASSUMPTION fallbacks for missing region/sector cells
    if "Africa" in sourced_curves and "commercial" not in sourced_curves["Africa"]:
        sourced_curves["Africa"]["commercial"] = {
            "status": "ASSUMPTION",
            "table_name": "N/A (Report p.22: 'No commerce functions are available for Africa'; using Africa residential proxy)",
            "pdf_page": None,
            "depths_m": list(sourced_curves["Africa"]["residential"]["depths_m"]),
            "damage_ratio": list(sourced_curves["Africa"]["residential"]["damage_ratio"]),
        }
    if "Oceania" in sourced_curves and "industrial" not in sourced_curves["Oceania"]:
        sourced_curves["Oceania"]["industrial"] = {
            "status": "ASSUMPTION",
            "table_name": "N/A (Report p.31: 'No industry functions available for Oceania'; using Oceania commercial proxy)",
            "pdf_page": None,
            "depths_m": list(sourced_curves["Oceania"]["commercial"]["depths_m"]),
            "damage_ratio": list(sourced_curves["Oceania"]["commercial"]["damage_ratio"]),
        }
    # Europe in Appendix F (PDF pp. 104-106) only has plots, no numeric table in PDF
    if "Europe" not in sourced_curves and "North America" in sourced_curves:
        sourced_curves["Europe"] = {}
        for btype in ("residential", "commercial", "industrial"):
            sourced_curves["Europe"][btype] = {
                "status": "ASSUMPTION",
                "table_name": "N/A (Appendix F pp.104-106 contains plots only, no numeric tables; North America proxy)",
                "pdf_page": None,
                "depths_m": list(sourced_curves["North America"][btype]["depths_m"]),
                "damage_ratio": list(sourced_curves["North America"][btype]["damage_ratio"]),
            }

    return {
        "metadata": {
            "source_document": "global_flood_depth-damage_functions__10042017.pdf",
            "citation": "Huizinga, J., De Moel, H., & Szewczyk, W. (2017). Global flood depth-damage functions. JRC EUR 28552 EN.",
            "note": (
                "Flood-only depth-damage functions (0-6 m). Tables 3-1 through 3-13 are SOURCED "
                "directly from the JRC PDF. Missing continent/sector cells (Africa commerce, "
                "Oceania industry, Europe numeric tables) remain labeled ASSUMPTION."
            ),
        },
        "default_region": "North America",
        "curves": sourced_curves,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Huizinga et al. 2017 JRC depth-damage tables.")
    parser.add_argument(
        "--pdf",
        type=Path,
        default=Path.home() / "Downloads" / "global_flood_depth-damage_functions__10042017.pdf",
    )
    parser.add_argument("--out", type=Path, default=CONFIGS_DIR / "depth_damage.yaml")
    args = parser.parse_args()

    sourced = parse_jrc_depth_damage_tables(args.pdf)
    payload = build_depth_damage_yaml(sourced)
    args.out.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    print(f"Saved JRC depth-damage curves -> {args.out}")
    for region, btypes in payload["curves"].items():
        for btype, info in btypes.items():
            print(f"  {region:<14} | {btype:<12} | {info['status']:<10} | p.{info.get('pdf_page')} | {info['table_name'][:60]}")


if __name__ == "__main__":
    main()
