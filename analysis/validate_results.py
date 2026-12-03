"""Validate benchmark JSON against the repository's published schema."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument(
        "--schema",
        type=Path,
        default=Path("schemas/benchmark-result.schema.json"),
    )
    args = parser.parse_args()

    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema, format_checker=FormatChecker())

    errors = []
    for result_path in args.results:
        data = json.loads(result_path.read_text(encoding="utf-8"))
        for error in sorted(validator.iter_errors(data), key=lambda item: str(list(item.path))):
            location = ".".join(str(part) for part in error.absolute_path) or "$"
            errors.append("{}: {}: {}".format(result_path, location, error.message))

    if errors:
        raise SystemExit("Benchmark schema validation failed:\n" + "\n".join(errors))
    print("Validated {} benchmark result file(s) against {}.".format(
        len(args.results), args.schema
    ))


if __name__ == "__main__":
    main()
