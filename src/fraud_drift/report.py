"""Run the queries in sql/ and write the monthly report to results/monthly_report.md."""

from pathlib import Path

import duckdb

from fraud_drift import data

SQL = Path("sql")


def queries() -> dict[str, str]:
    return {path.stem: path.read_text() for path in sorted(SQL.glob("*.sql"))}


def to_markdown(columns: list[str], rows: list[tuple]) -> str:
    def cell(value) -> str:
        if value is None:
            return ""
        return f"{value:.2f}" if isinstance(value, float) else str(value)

    lines = [columns, ["---"] * len(columns), *[[cell(v) for v in row] for row in rows]]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def main() -> None:
    parts = ["# Monthly report", "Written by `fraud_drift.report` from the queries in `sql/`."]
    with duckdb.connect(str(data.DB), read_only=True) as con:
        for name, sql in queries().items():
            title = sql.splitlines()[0].removeprefix("--").strip()
            result = con.execute(sql)
            columns = [c[0] for c in result.description]
            parts += [f"## {title}", to_markdown(columns, result.fetchall()), f"Query: `{name}`"]
    Path("results/monthly_report.md").write_text("\n\n".join(parts) + "\n")


if __name__ == "__main__":
    main()
