import argparse
import json

from backend.app.db.session import SessionLocal, init_db
from backend.app.services.detection_runner import persist_single_detection
from backend.app.services.prediction_service import prediction_service
from backend.app.services.replay import replay_csv
from backend.app.services.validation import save_report, validate_csv


def main():
    parser = argparse.ArgumentParser(description="Cloud NIDS developer CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", help="Validate a CSV dataset")
    validate.add_argument("csv_path")
    validate.add_argument("--label-column", default="Label")
    validate.add_argument("--report", default="validation_report.json")

    replay = sub.add_parser("replay", help="Replay CSV rows as a simulated stream")
    replay.add_argument("csv_path")
    replay.add_argument("--interval", type=float, default=0.25)
    replay.add_argument("--limit", type=int, default=None)
    replay.add_argument("--infer", action="store_true", help="Run ML inference on each replayed row")
    replay.add_argument("--persist", action="store_true", help="Save inference results to PostgreSQL")
    replay.add_argument("--label-column", default="Label")

    args = parser.parse_args()

    if args.command == "validate":
        report = validate_csv(args.csv_path, args.label_column)
        save_report(report, args.report)
        print(json.dumps(report, indent=2))
        print(f"\nReport saved to: {args.report}")

    elif args.command == "replay":
        db = None
        if args.persist:
            init_db()
            db = SessionLocal()

        try:
            for index, event in enumerate(replay_csv(args.csv_path, args.interval, args.limit), 1):
                cleaned = {str(k).strip(): v for k, v in event.items()}
                gt = str(cleaned.pop(args.label_column)) if args.label_column in cleaned else None
                for col in prediction_service.TARGET_COLUMNS:
                    cleaned.pop(col, None)

                output = {"event_number": index, "ground_truth": gt}
                if args.infer:
                    pred = prediction_service.predict_both(cleaned)
                    output["prediction"] = pred
                    if db is not None:
                        saved = persist_single_detection(
                            db=db,
                            features=cleaned,
                            result=pred,
                            source_mode="cli_replay",
                            row_index=index,
                            ground_truth_label=gt,
                        )
                        output["event_id"] = saved.id
                else:
                    output["event"] = cleaned

                print(json.dumps(output, default=str))
        finally:
            if db is not None:
                db.close()


if __name__ == "__main__":
    main()