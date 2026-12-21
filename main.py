"""Run FlyWire preprocessing and CPU validation from the repository root."""
import argparse
import csv
import filecmp
import gzip
import shutil
from pathlib import Path
import zlib


def check_data(directory):
    from connectome.loader import DEFAULT_FILENAMES

    required = {
        "classification": {"root_id", "super_class"},
        "connections": {"pre_root_id", "post_root_id", "syn_count", "nt_type"},
        "cell_types": {"root_id"},
        "neurons": {"root_id"},
    }
    errors = []
    for table, name in DEFAULT_FILENAMES.items():
        path = directory / name
        try:
            with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
                rows = csv.reader(stream)
                missing = required[table] - set(next(rows, []))
                if missing:
                    errors.append(f"{path} missing columns {sorted(missing)}")
                elif not next(rows, None):
                    errors.append(f"{path} has no records")
        except (OSError, EOFError, UnicodeError, csv.Error, zlib.error) as exc:
            errors.append(f"{path} ({exc})")
    return errors


def prepare_tests(directory):
    from connectome.loader import DEFAULT_FILENAMES

    target = Path("data/flywire_test")
    target.mkdir(parents=True, exist_ok=True)
    for key in ("connections", "cell_types"):
        source = directory / DEFAULT_FILENAMES[key]
        dest = target / (source.name.removesuffix(".csv.gz") + ".download")
        if dest.exists():
            if not filecmp.cmp(source, dest, shallow=False):
                raise FileExistsError(f"Different data already exists at {dest}")
            continue
        with source.open("rb") as src, dest.open("xb") as dst:
            shutil.copyfileobj(src, dst)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="show available workflows")
    commands.add_parser("stage2", help="run CPU neuron correctness checks")
    for name, help_text in [
        ("check-data", "check four gzip headers and first records"),
        ("stage1", "build graph and metadata in data/processed"),
        ("prepare-tests", "copy the two exports used by standalone experiments"),
    ]:
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args(argv)
    if args.command == "status":
        print("Stage 1 builds a sparse graph from four FAFB v783 exports.")
        print("Stage 2 runs CPU neuron checks without FlyWire data.")
        print("Later experiments run separately. See README.md.")
    elif args.command == "stage2":
        from test_stage2 import run_correctness_tests
        run_correctness_tests()
    else:
        errors = check_data(args.data_dir)
        if errors:
            print(*errors, sep="\\n")
            print("See README.md for the four required FAFB v783 exports.")
            return 2
        if args.command == "prepare-tests":
            try:
                prepare_tests(args.data_dir)
            except OSError as exc:
                parser.error(str(exc))
            print("Standalone test inputs ready in data/flywire_test")
        elif args.command == "stage1":
            from test_stage1 import main as build_graph
            build_graph(args.data_dir)
        else:
            print("All four headers and first records are present.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
