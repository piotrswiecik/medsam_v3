import argparse
import json
import sys

from pydantic import ValidationError

from train import run_pipeline

from typedefs import Config


def main():
    parser = argparse.ArgumentParser(description="MedSAM training pipeline")
    parser.add_argument("--config", type=str, default="config.json", help="Path to config file")
    parser.add_argument("--use-augmentations", action="store_true", help="Whether to use data augmentations during training")
    args = parser.parse_args()

    print(f"[INFO] Hello from medsam-pipeline! Using config from: {args.config}")

    try:
        with open(args.config, 'r') as f:
            config = Config.model_validate_json(f.read())

    except Exception as e:
        if isinstance(e, ValidationError):
            for item in json.loads(e.json()):
                if item["type"] == "missing":
                    print(f"[ERROR] Missing config setting in {args.config}: {item.get('loc')}")
                else:
                    print(f"[ERROR] Invalid config setting in {args.config}: {item.get('loc')} {item.get('msg')}")
            sys.exit(1)

    print("[INFO] Configuration:")
    for item in config.model_dump().items():
        print(f"  {item[0]}: {item[1]}")

    run_pipeline(config)

if __name__ == "__main__":
    main()
    