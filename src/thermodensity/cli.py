"""Command-line interface for the CHAMP reference workflow."""
import argparse
import json
from .reference import export_results, verify_reference
def main(argv=None):
    parser = argparse.ArgumentParser(prog="thermodensity")
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify-reference")
    verify.add_argument("--config", required=True)
    verify.add_argument("--data-root", required=True)
    export = commands.add_parser("export-results")
    export.add_argument("--config", required=True)
    export.add_argument("--data-root", required=True)
    export.add_argument("--output-dir", required=True)
    inspect_command = commands.add_parser("inspect-inputs")
    inspect_command.add_argument("--config", required=True)
    inspect_command.add_argument("--data-root", required=True)
    prepare_command = commands.add_parser("prepare")
    prepare_command.add_argument("--config", required=True)
    prepare_command.add_argument("--data-root", required=True)
    prepare_command.add_argument("--run-dir", required=True)
    for name in ["fit", "model-status", "forecast", "report"]:
        command = commands.add_parser(name)
        command.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    if args.command == "verify-reference":
        result = verify_reference(args.config, args.data_root)
    elif args.command == "export-results":
        result = export_results(
            args.config, args.data_root, args.output_dir
        )
    elif args.command == "inspect-inputs":
        from .preparation import inspect_inputs
        result = inspect_inputs(args.config, args.data_root)
    elif args.command == "prepare":
        from .preparation import prepare
        result = prepare(args.config, args.data_root, args.run_dir)
    elif args.command == "fit":
        from .training import fit_pretest
        result = fit_pretest(args.run_dir)
    elif args.command == "model-status":
        from .training import inspect_models
        result = inspect_models(args.run_dir)
    elif args.command == "forecast":
        from .forecasting import forecast
        result = forecast(args.run_dir)
    elif args.command == "report":
        from .reporting import report
        result = report(args.run_dir)
    else:
        raise ValueError("Unsupported command.")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0
