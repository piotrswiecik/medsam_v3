import argparse
import json
import sys
import os
from pydantic import ValidationError
from typedefs import Config
from inference import run_prediction
import datetime
import random


def samples_arg(v):
    try:
        return int(v)
    except ValueError:
        return v


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MedSAM inference")
    parser.add_argument("--config", type=str, default="config.json", help="Path to config file")
    parser.add_argument("--path", type=str, help="Path to image file or image directory")
    parser.add_argument("--model", type=str, help="Path to SAM model checkpoint")
    parser.add_argument("--samples", type=samples_arg, default=5, help="Number of random samples to select from directory or a list of indices")
    args = parser.parse_args()

    if not args.path:
        print("[ERROR] --path is required in prediction mode")
        sys.exit(1)
    if not args.model:
        print("[ERROR] --model is required in prediction mode")
        sys.exit(1)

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

    images = []

    if os.path.isfile(args.path):
        images.append(args.path)
    
    elif os.path.isdir(args.path):
        if isinstance(args.samples, int):
            for dirpath, dirnames, filenames in os.walk(args.path):
                for filename in filenames:
                    images.append(os.path.join(dirpath, filename))
            random.shuffle(images)
            images = images[:args.samples]
        elif isinstance(args.samples, str):
            indices = [int(idx) for idx in args.samples.split(",")]
            images = [
                os.path.join(args.path, f"{i}.png")
                for i in indices
            ]
            print(images)
        

    save_dir = f"./data/predictions/{datetime.datetime.now().strftime('%Y%m%d_%H%M')}"

    for index, image in enumerate(images):
        save_path = os.path.join(save_dir, os.path.basename(image))
        print(f"Running sample #{index+1}: {save_path}")
        run_prediction(config, image, args.model, save_path)