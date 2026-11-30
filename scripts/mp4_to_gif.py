"""将 Google Drive 下载的 LIBERO / ALOHA 仿真评测 MP4 转换为适合 GitHub README 展示的轻量 GIF。

用法示例：
  python scripts/mp4_to_gif.py \
    --input /path/to/t00_ep00_..._success.mp4 \
    --output docs/figures/demo_libero_success.gif \
    --fps 10 --stride 2 --width 320
"""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
from PIL import Image


def convert_mp4_to_gif(
    input_path: Path,
    output_path: Path,
    *,
    fps: int = 10,
    stride: int = 2,
    width: int | None = 320,
    max_frames: int = 120,
) -> tuple[int, float]:
    reader = imageio.get_reader(str(input_path))
    frames = []
    try:
        for idx, frame in enumerate(reader):
            if idx % stride != 0:
                continue
            img = Image.fromarray(frame)
            if width is not None and img.width > width:
                new_h = max(1, int(img.height * (width / img.width)))
                img = img.resize((width, new_h), Image.Resampling.LANCZOS)
            frames.append(img)
            if len(frames) >= max_frames:
                break
    finally:
        reader.close()

    if not frames:
        raise ValueError(f"未能从视频读取到有效帧: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(1000 / max(1, fps))
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    size_mb = output_path.stat().st_size / (1024 * 1024)
    return len(frames), size_mb


def main():
    parser = argparse.ArgumentParser(description="将仿真录屏 MP4 压缩转为 GitHub README 展示 GIF")
    parser.add_argument("--input", required=True, help="输入 MP4 视频路径")
    parser.add_argument("--output", required=True, help="输出 GIF 路径")
    parser.add_argument("--fps", type=int, default=10, help="GIF 播放帧率")
    parser.add_argument("--stride", type=int, default=2, help="抽帧步长（2 表示隔帧采样）")
    parser.add_argument("--width", type=int, default=320, help="缩放目标宽度（像素）")
    parser.add_argument("--max-frames", type=int, default=120, help="最多保留帧数")
    args = parser.parse_args()

    n_frames, size_mb = convert_mp4_to_gif(
        Path(args.input),
        Path(args.output),
        fps=args.fps,
        stride=args.stride,
        width=args.width,
        max_frames=args.max_frames,
    )
    print(f"转换完成: {args.output} ({n_frames} 帧, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
