import argparse
from dataclasses import asdict
import json
from .hardware import probe_hardware


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("hardware", "benchmark"))
    args = parser.parse_args()
    if args.command == "hardware":
        print(json.dumps(asdict(probe_hardware()), indent=2))
    else:
        from .benchmark_speed import run

        run()


if __name__ == "__main__":
    main()
