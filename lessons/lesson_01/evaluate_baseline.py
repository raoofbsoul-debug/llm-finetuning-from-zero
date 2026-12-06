
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = ROOT / "outputs/lesson_01/baseline_predictions.jsonl"

REQUIRED_FIELDS = ["event_type", "date", "time", "person"]


def parse_prediction(text):
    """Return parsed JSON and whether the raw response is valid JSON."""
    try:
        return json.loads(text), True
    except (json.JSONDecodeError, TypeError):
        pass

    # Remove one surrounding Markdown JSON code fence.
    match = re.fullmatch(
        r"\s*```(?:json)?\s*\n(.*?)\n```\s*",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    if match:
        try:
            return json.loads(match.group(1)), False
        except json.JSONDecodeError:
            pass

    return None, False


def evaluate():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Missing predictions: {INPUT_FILE}\n"
            "Run Lesson 1 inference first."
        )

    records = [
        json.loads(line)
        for line in INPUT_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if not records:
        raise ValueError("No prediction records found.")

    total = len(records)
    strict_valid = 0
    extractable_valid = 0
    complete = 0
    correct_fields = 0
    exact_records = 0

    print("\nBASELINE EVALUATION")
    print("=" * 65)

    for record in records:
        expected = record["expected"]
        prediction, strict = parse_prediction(
            record["prediction_raw"]
        )

        strict_valid += int(strict)

        valid_object = isinstance(prediction, dict)
        extractable_valid += int(valid_object)

        if not valid_object:
            prediction = {}

        has_all_fields = all(
            field in prediction for field in REQUIRED_FIELDS
        )
        complete += int(has_all_fields)

        matches = sum(
            field in prediction
            and prediction[field] == expected[field]
            for field in REQUIRED_FIELDS
        )

        correct_fields += matches
        exact = (
            has_all_fields
            and all(
                prediction[field] == expected[field]
                for field in REQUIRED_FIELDS
            )
        )
        exact_records += int(exact)

        print(
            f"{record['id']}: "
            f"strict_json={strict}, "
            f"complete={has_all_fields}, "
            f"correct_fields={matches}/4, "
            f"exact={exact}"
        )

    def percentage(count, denominator):
        return 100 * count / denominator

    metrics = {
        "total_examples": total,
        "strict_json_validity_percent":
            percentage(strict_valid, total),
        "extractable_json_validity_percent":
            percentage(extractable_valid, total),
        "required_field_completeness_percent":
            percentage(complete, total),
        "field_accuracy_percent":
            percentage(correct_fields, total * len(REQUIRED_FIELDS)),
        "exact_record_accuracy_percent":
            percentage(exact_records, total),
    }

    print("\nSUMMARY")
    print("=" * 65)

    for key, value in metrics.items():
        print(f"{key}: {value}")

    output_file = ROOT / "outputs/lesson_01/baseline_metrics.json"
    output_file.write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\nMetrics saved to: {output_file}")


if __name__ == "__main__":
    evaluate()
