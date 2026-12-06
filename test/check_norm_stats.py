"""用合成 LIBERO 样本验证统计脚本；不下载数据、词表或模型。"""

from dataclasses import replace
from pathlib import Path
import runpy
import sys
import tempfile
from unittest.mock import patch

import numpy as np
from openpi.shared import normalize


PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from train_config import build_train_config


def main():
    samples = [
        {
            "state": np.arange(8, dtype=np.float32) + index,
            "actions": np.arange(70, dtype=np.float32).reshape(10, 7) + index,
            "image": np.zeros((8, 8, 3), dtype=np.uint8),
            "wrist_image": np.zeros((8, 8, 3), dtype=np.uint8),
            "prompt": "synthetic task",
        }
        for index in range(64)
    ]
    entry = runpy.run_path(str(PROJECT_DIR / "compute_norm_stats.py"))

    with tempfile.TemporaryDirectory(dir=PROJECT_DIR / "test", prefix="norm_stats_") as output:
        config = replace(build_train_config(), assets_base_dir=output)
        with (
            patch.dict(entry["main"].__globals__, {"build_train_config": lambda: config}),
            patch("openpi.training.data_loader.create_torch_dataset", return_value=samples),
            patch("openpi.models.tokenizer.PaligemmaTokenizer"),
        ):
            entry["main"]()

        loaded = normalize.load(config.assets_dirs / config.data.repo_id)
        assert set(loaded) == {"state", "actions"}
        for key in ("state", "actions"):
            expected = np.concatenate(
                [sample[key].reshape(-1, sample[key].shape[-1]) for sample in samples],
                axis=0,
            )
            actual = loaded[key]
            np.testing.assert_allclose(actual.mean, expected.mean(axis=0), rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(actual.std, expected.std(axis=0), rtol=1e-4, atol=1e-4)
            assert actual.q01.shape == actual.mean.shape
            assert actual.q99.shape == actual.mean.shape
            assert np.isfinite(actual.q01).all() and np.isfinite(actual.q99).all()
            assert (actual.q01 <= actual.q99).all()

    print("通过：官方预处理、两批统计、JSON 保存及回读；未下载数据或模型。")


if __name__ == "__main__":
    main()
