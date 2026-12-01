"""Extract restoration-time tables from the FEMA Hazus 6.1 Flood Model Technical Manual PDF.

Uses PyMuPDF (free, offline). Only extracts tables actually present in the PDF and
records exact PDF page numbers and table names. Does NOT fabricate Earthquake/Hurricane
damage-state lognormal parameters that are absent from the Flood manual.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import pymupdf as fitz
import yaml

from src.config import CONFIGS_DIR

# Regex matching rows like "-4 0 180" or "0 4 360"
_ROW_RE = re.compile(r"^(-?\d+)\s+(-?\d+)\s+(\d+)$")


def parse_hazus_flood_restoration_tables(pdf_path: Path) -> list[dict[str, Any]]:
    """Parse Table 6-4 through Table 6-15 (GBS Maximum Restoration Time) from Hazus Flood PDF."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"HAZUS PDF not found: {pdf_path}")

    doc = fitz.open(pdf_path)
    extracted: list[dict[str, Any]] = []
    current_table: dict[str, Any] | None = None

    # Tables 6-4 through 6-15 appear on PDF pages 54..57 (1-indexed)
    for page_idx in range(53, min(58, len(doc))):
        page_num = page_idx + 1
        lines = [ln.strip() for ln in doc[page_idx].get_text("text").splitlines() if ln.strip()]
        i = 0
        while i < len(lines):
            ln = lines[i]
            if ln.startswith("Table 6-") and "Maximum Restoration Time" in ln:
                title = ln
                # Handle wrapped title lines (e.g. Table 6-7 spans two lines)
                if i + 1 < len(lines) and "Occupancies" in lines[i + 1] and not lines[i + 1].startswith("Minimum"):
                    title = f"{title} {lines[i + 1]}"
                    i += 1
                current_table = {
                    "table_name": title,
                    "pdf_page": page_num,
                    "status": "SOURCED",
                    "rows": [],
                }
                extracted.append(current_table)
            elif current_table is not None:
                # In PyMuPDF text order, each cell may be on its own line: min_ft, max_ft, days
                if i + 2 < len(lines):
                    joined = f"{lines[i]} {lines[i + 1]} {lines[i + 2]}"
                    m = _ROW_RE.match(joined)
                    if m:
                        current_table["rows"].append(
                            {
                                "min_depth_ft": int(m.group(1)),
                                "max_depth_ft": int(m.group(2)),
                                "max_days_restoration": int(m.group(3)),
                            }
                        )
                        i += 3
                        continue
            i += 1

    return [t for t in extracted if t["rows"]]


def build_recovery_yaml_dict(tables: list[dict[str, Any]]) -> dict[str, Any]:
    """Build configs/recovery.yaml combining sourced Hazus Flood tables + ASSUMPTION damage-state params."""
    occupancy_mapping = {
        "residential": {
            "hazus_occupancy": "RES1",
            "table_ref": "Table 6-4 (PDF p. 54, Manual p. 6-10)",
            "status": "SOURCED",
        },
        "commercial": {
            "hazus_occupancy": "COM1",
            "table_ref": "Table 6-8 (PDF p. 55, Manual p. 6-11)",
            "status": "SOURCED",
        },
        "industrial": {
            "hazus_occupancy": "IND1",
            "table_ref": "Table 6-11 (PDF p. 56, Manual p. 6-12)",
            "status": "SOURCED",
        },
    }

    return {
        "metadata": {
            "source_manual": "fema_hazus-flood-model-technical-manual-6-1.pdf",
            "manual_type": "Flood Model Technical Manual v6.1",
            "note": (
                "HAZUS Flood expresses restoration as deterministic 'Maximum Days for Restoration' "
                "by flood depth (ft) and occupancy (Tables 6-4 to 6-15, PDF pp. 54-57). "
                "It does NOT provide discrete structural damage-state lognormal (median, beta) "
                "curves (those are in Hazus Earthquake/Hurricane manuals). Therefore, "
                "hazus_flood_restoration_tables are SOURCED, while xbd_to_hazus_mapping and "
                "recovery_distributions remain ASSUMPTION."
            ),
        },
        "xbd_to_hazus_mapping": {
            1: {
                "xbd_label": "no-damage",
                "hazus_state": "none",
                "status": "ASSUMPTION",
                "note": "User/author approximation; xBD 4-class scale is not identical to Hazus damage states.",
            },
            2: {
                "xbd_label": "minor-damage",
                "hazus_state": "slight",
                "status": "ASSUMPTION",
                "note": "User/author approximation; xBD 4-class scale is not identical to Hazus damage states.",
            },
            3: {
                "xbd_label": "major-damage",
                "hazus_state": "moderate_to_extensive",
                "status": "ASSUMPTION",
                "note": "User/author approximation; xBD 4-class scale is not identical to Hazus damage states.",
            },
            4: {
                "xbd_label": "destroyed",
                "hazus_state": "complete",
                "status": "ASSUMPTION",
                "note": "User/author approximation; xBD 4-class scale is not identical to Hazus damage states.",
            },
        },
        "recovery_distributions": {
            1: {
                "name": "no-damage",
                "median_days": 1.0,
                "beta": 0.30,
                "initial_functionality_pct": 100.0,
                "status": "ASSUMPTION",
                "source": "approximate, replace with values from FEMA HAZUS Earthquake/Hurricane technical manual",
            },
            2: {
                "name": "minor-damage",
                "median_days": 14.0,
                "beta": 0.50,
                "initial_functionality_pct": 75.0,
                "status": "ASSUMPTION",
                "source": "approximate, replace with values from FEMA HAZUS Earthquake/Hurricane technical manual",
            },
            3: {
                "name": "major-damage",
                "median_days": 90.0,
                "beta": 0.60,
                "initial_functionality_pct": 30.0,
                "status": "ASSUMPTION",
                "source": "approximate, replace with values from FEMA HAZUS Earthquake/Hurricane technical manual",
            },
            4: {
                "name": "destroyed",
                "median_days": 365.0,
                "beta": 0.65,
                "initial_functionality_pct": 0.0,
                "status": "ASSUMPTION",
                "source": "approximate (Note: Hazus Flood Table 6-4 max restoration for RES1 0-4ft is 360d and 8-24ft is 720d)",
            },
        },
        "building_type_to_hazus_occupancy": occupancy_mapping,
        "hazus_flood_restoration_tables": tables,
        "simulation": {
            "monte_carlo_draws": 500,
            "horizon_days": 365,
            "seed": 42,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Hazus Flood restoration tables into configs/recovery.yaml.")
    parser.add_argument(
        "--pdf",
        type=Path,
        default=Path.home() / "Downloads" / "fema_hazus-flood-model-technical-manual-6-1.pdf",
    )
    parser.add_argument("--out", type=Path, default=CONFIGS_DIR / "recovery.yaml")
    args = parser.parse_args()

    tables = parse_hazus_flood_restoration_tables(args.pdf)
    payload = build_recovery_yaml_dict(tables)
    args.out.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    print(f"Extracted {len(tables)} Hazus Flood restoration tables -> {args.out}")
    for t in tables:
        print(f"  p.{t['pdf_page']}: {t['table_name']} ({len(t['rows'])} depth rows)")


if __name__ == "__main__":
    main()
