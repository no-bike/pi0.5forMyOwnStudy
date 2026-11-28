import logging
from pathlib import Path
import runpy
import argparse

from train_config import build_train_config

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", default="lora_smoke_01")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-train-steps", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO)

    args = parse_args()
    train_config = build_train_config(
        exp_name=args.exp_name,
        batch_size=args.batch_size,
        num_train_steps=args.num_train_steps,
        resume=args.resume,
    )

    openpi_dir = Path(__file__).resolve().parent.parent/"openpi"
    train_script = openpi_dir/ "scripts" / "train.py"

    if not train_script.is_file():
        raise FileNotFoundError(f"Train script not found: {train_script}")

    train_module = runpy.run_path(str(train_script))
    train_module["main"](train_config)


if __name__ == "__main__":
    main()