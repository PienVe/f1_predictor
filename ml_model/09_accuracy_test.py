"""Vergelijk een opgeslagen racevoorspelling met de echte uitslag, zonder training."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"


def validate_positions(frame, column, label):
    frame = frame.copy()
    required = {"year", "round", "driverCode", column}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{label}: ontbrekende kolommen {sorted(missing)}.")
    if frame.empty or frame[list(required)].isna().any().any():
        raise ValueError(f"{label}: lege of onvolledige gegevens.")
    for key in ["year", "round", column]:
        frame[key] = pd.to_numeric(frame[key], errors="raise")
        if not np.isfinite(frame[key]).all() or frame[key].mod(1).ne(0).any():
            raise ValueError(f"{label}: {key} moet gehele, eindige getallen bevatten.")
        frame[key] = frame[key].astype(int)
    frame["driverCode"] = frame["driverCode"].astype(str).str.strip().str.upper()
    if frame["driverCode"].eq("").any() or frame["driverCode"].duplicated().any():
        raise ValueError(f"{label}: lege of dubbele coureurcodes.")
    if len(frame[["year", "round"]].drop_duplicates()) != 1:
        raise ValueError(f"{label}: selecteer precies één race.")
    if sorted(frame[column].tolist()) != list(range(1, len(frame) + 1)):
        raise ValueError(f"{label}: verwacht een complete uitslag met unieke posities 1 t/m {len(frame)}.")
    return frame


def compare(prediction, actual):
    prediction = validate_positions(prediction, "predicted_position", "Voorspelling")
    actual = validate_positions(actual, "position", "Echte uitslag")
    if tuple(prediction.iloc[0][["year", "round"]]) != tuple(actual.iloc[0][["year", "round"]]):
        raise ValueError("Voorspelling en uitslag horen niet bij dezelfde race.")
    predicted_drivers = set(prediction["driverCode"])
    actual_drivers = set(actual["driverCode"])
    if predicted_drivers != actual_drivers:
        raise ValueError(
            f"Deelnemers verschillen. Zonder echte uitslag: {sorted(predicted_drivers - actual_drivers)}; "
            f"zonder voorspelling: {sorted(actual_drivers - predicted_drivers)}. "
            "Er wordt geen gedeeltelijke accuracy berekend."
        )
    columns = ["driverCode", "predicted_position"]
    grid_column = next((c for c in ["original_grid", "grid"] if c in prediction), None)
    if grid_column:
        columns.append(grid_column)
    result = prediction[columns].merge(
        actual[["driverCode", "position"]], on="driverCode", validate="one_to_one"
    ).rename(columns={"position": "actual_position"})
    result["signed_error"] = result["predicted_position"] - result["actual_position"]
    result["absolute_error"] = result["signed_error"].abs()
    result["exact_match"] = result["absolute_error"].eq(0)
    result = result.sort_values("predicted_position").reset_index(drop=True)
    predicted_winner = result.loc[result.predicted_position.eq(1), "driverCode"].iloc[0]
    actual_winner = result.loc[result.actual_position.eq(1), "driverCode"].iloc[0]
    metrics = {
        "drivers": len(result),
        "mean_absolute_error": float(result.absolute_error.mean()),
        "exact_position_accuracy_pct": float(result.exact_match.mean() * 100),
        "within_2_positions_pct": float(result.absolute_error.le(2).mean() * 100),
        "predicted_winner": predicted_winner,
        "actual_winner": actual_winner,
        "winner_correct": bool(predicted_winner == actual_winner),
    }
    for name, size in [("podium", 3), ("top10", 10)]:
        size = min(size, len(result))
        predicted = set(result.loc[result.predicted_position.le(size), "driverCode"])
        observed = set(result.loc[result.actual_position.le(size), "driverCode"])
        metrics[f"{name}_correct_drivers"] = len(predicted & observed)
        metrics[f"{name}_size"] = size
        metrics[f"{name}_membership_accuracy_pct"] = len(predicted & observed) / size * 100
    # Baseline alleen met een volledige opgeslagen startopstelling.
    metrics["baseline_mae"] = None
    if grid_column:
        grid = pd.to_numeric(result[grid_column], errors="coerce")
        valid = np.isfinite(grid) & grid.ge(0) & grid.mod(1).eq(0)
        positive = grid[grid.gt(0)]
        if valid.all() and not positive.duplicated().any():
            baseline = result.assign(baseline_grid=grid.replace(0, np.nan)).sort_values(
                ["baseline_grid", "driverCode"], na_position="last"
            )
            baseline["baseline_position"] = range(1, len(baseline) + 1)
            result = result.merge(baseline[["driverCode", "baseline_position"]], on="driverCode")
            metrics["baseline_mae"] = float(
                (result.baseline_position - result.actual_position).abs().mean()
            )
    return result, metrics


def select_prediction(folder):
    candidates = []
    for path in sorted(folder.glob("prediction*.csv")):
        try:
            frame = pd.read_csv(path)
            checked = validate_positions(frame, "predicted_position", "Voorspelling")
        except (ValueError, OSError):
            continue
        candidates.append(path)
        row = checked.iloc[0]
        print(f"{len(candidates)}: {path.name} — {int(row['year'])}, ronde {int(row['round'])}")
    if not candidates:
        raise ValueError(f"Geen volledige voorspellingen gevonden in {folder}. Gebruik --prediction PAD.")
    try:
        choice = int(input("Welke opgeslagen voorspelling wil je testen? "))
    except (ValueError, EOFError):
        raise ValueError("Kies een geldig nummer of gebruik --prediction PAD.") from None
    if not 1 <= choice <= len(candidates):
        raise ValueError("Ongeldige keuze.")
    return candidates[choice - 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, help="Opgeslagen voorspelling van vóór de race")
    parser.add_argument("--actual", type=Path, help="CSV met echte uitslagen; standaard het jaarbestand")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    prediction_path = args.prediction or select_prediction(args.data_dir / "predictions")
    prediction = validate_positions(pd.read_csv(prediction_path), "predicted_position", "Voorspelling")
    year = int(prediction.iloc[0]["year"])
    rnd = int(prediction.iloc[0]["round"])
    actual_path = args.actual
    if actual_path is None:
        actual_path = args.data_dir / f"race_results_{year}.csv"
        if not actual_path.exists():
            actual_path = args.data_dir / "race_results_with_features.csv"
    actual = pd.read_csv(actual_path)
    if "round" not in actual:
        raise ValueError("De echte uitslagen missen de kolom round.")
    if "year" not in actual:
        if args.actual is not None:
            raise ValueError("Een expliciet uitslagbestand moet de kolom year bevatten.")
        actual["year"] = year
    actual = actual.loc[
        pd.to_numeric(actual["year"], errors="raise").eq(year)
        & pd.to_numeric(actual["round"], errors="raise").eq(rnd)
    ]
    if actual.empty:
        raise ValueError(f"Geen echte uitslag voor {year}, ronde {rnd} in {actual_path}. Werk eerst je jaarbestand bij.")
    result, metrics = compare(prediction, actual)
    metrics.update(year=year, round=rnd, prediction_file=str(prediction_path.resolve()), actual_file=str(actual_path.resolve()))
    print(f"\nAccuracytest — {year}, ronde {rnd}")
    print(result.to_string(index=False))
    print(f"\nGemiddelde afwijking: {metrics['mean_absolute_error']:.2f} plaatsen (lager is beter)")
    print(f"Exacte positie correct: {metrics['exact_position_accuracy_pct']:.1f}%")
    print(f"Binnen twee plaatsen: {metrics['within_2_positions_pct']:.1f}%")
    print(f"Winnaar: voorspeld {metrics['predicted_winner']}, werkelijk {metrics['actual_winner']} — {'goed' if metrics['winner_correct'] else 'fout'}")
    for key, label in [("podium", "Podium"), ("top10", "Top 10")]:
        print(f"{label}: {metrics[key + '_correct_drivers']}/{metrics[key + '_size']} juiste coureurs (volgorde niet meegerekend)")
    if metrics["baseline_mae"] is not None:
        print(f"Startvolgorde als voorspelling: {metrics['baseline_mae']:.2f} plaatsen afwijking")
    folder = args.data_dir / "accuracy"
    folder.mkdir(parents=True, exist_ok=True)
    # Houd rapporten van verschillende opgeslagen voorspellingen gescheiden.
    stem = f"accuracy_{prediction_path.stem}"
    result.to_csv(folder / f"{stem}.csv", index=False)
    summary_path = folder / f"{stem}.json"
    summary_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRapporten opgeslagen in: {folder.resolve()}")

if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as error:
        raise SystemExit(f"Accuracytest gestopt: {error}") from None
