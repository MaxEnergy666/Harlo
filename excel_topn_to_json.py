#!/usr/bin/env python3
"""Convert first N rows of an Excel file to JSON with optional column/filter controls."""

import argparse
import json
import os
import sys
from typing import Any

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert first n rows from Excel to JSON (n is required)."
    )
    parser.add_argument("--excel", default="/root/autodl-tmp/liuxc/Verl-agent-Reverse/data_out/output_step_20260329_164640_40.xlsx", help="Input Excel path (.xlsx/.xls)")
    parser.add_argument("--n", type=int, default=50, help="Top N rows to export (required, > 0)")
    parser.add_argument("--sheet", default=0, help="Sheet name or index (default: 0)")
    parser.add_argument("--output", default=None, help="Output JSON path; default auto-generated")
    parser.add_argument(
        "--fields",
        default=None,
        help="Comma-separated fields to export; default exports all fields. Example: 'goal,action,prediction_rewards'",
    )
    parser.add_argument(
        "--columns",
        default=None,
        help="Backward-compatible alias of --fields",
    )
    parser.add_argument(
        "--where",
        default=None,
        help="Pandas query filter before taking top N, e.g. 'prediction_rewards < 1 and action != \"\"'",
    )
    parser.add_argument(
        "--summary-out",
        default=None,
        help="Optional path for summary JSON (row counts, selected columns)",
    )
    return parser.parse_args()


def _normalize_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    # Replace NaN/NaT with None for strict JSON compatibility.
    return df.where(pd.notnull(df), None).to_dict(orient="records")


def main() -> None:
    args = parse_args()

    if args.n <= 0:
        print("Error: --n must be > 0", file=sys.stderr)
        sys.exit(2)

    if not os.path.exists(args.excel):
        print(f"Error: Excel file not found: {args.excel}", file=sys.stderr)
        sys.exit(2)

    try:
        df = pd.read_excel(args.excel, sheet_name=args.sheet)
    except Exception as exc:
        print(f"Error: failed to read Excel: {exc}", file=sys.stderr)
        sys.exit(2)

    original_rows = len(df)

    if args.where:
        try:
            df = df.query(args.where)
        except Exception as exc:
            print(f"Error: invalid --where query: {exc}", file=sys.stderr)
            sys.exit(2)

    filtered_rows = len(df)

    # 默认导出所有字段；可通过 --fields 指定导出字段
    selected_fields = args.fields if args.fields is not None else args.columns

    if selected_fields and str(selected_fields).strip().lower() not in {"all", "*"}:
        cols = [c.strip() for c in str(selected_fields).split(",") if c.strip()]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            print(f"Error: columns not found: {missing}", file=sys.stderr)
            sys.exit(2)
        df = df[cols]
    else:
        cols = list(df.columns)

    if args.n > len(df):
        print(
            f"Error: --n={args.n} exceeds available rows after filter ({len(df)})",
            file=sys.stderr,
        )
        sys.exit(2)

    df_topn = df.head(args.n)
    records = _normalize_records(df_topn)

    if args.output:
        out_path = args.output
    else:
        base, _ = os.path.splitext(args.excel)
        out_path = f"{base}_top_{args.n}.json"

    try:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
    except Exception as exc:
        print(f"Error: failed to write output JSON: {exc}", file=sys.stderr)
        sys.exit(2)

    print(f"Done. Wrote {len(records)} rows to {out_path}")

    if args.summary_out:
        summary = {
            "excel": args.excel,
            "sheet": args.sheet,
            "original_rows": original_rows,
            "rows_after_filter": filtered_rows,
            "rows_exported": len(records),
            "columns": cols,
            "where": args.where,
            "output": out_path,
        }
        try:
            with open(args.summary_out, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            print(f"Summary written to {args.summary_out}")
        except Exception as exc:
            print(f"Error: failed to write summary JSON: {exc}", file=sys.stderr)
            sys.exit(2)


if __name__ == "__main__":
    main()
