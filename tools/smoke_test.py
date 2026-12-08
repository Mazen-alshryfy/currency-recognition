"""Exercise the supplied model on synthetic media without opening a camera."""

from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
from ultralytics import YOLO
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main_app import DEFAULT_MODEL, parse_args, run  # noqa: E402


def main():
    model = YOLO(str(DEFAULT_MODEL))
    with (ROOT / "data (1).yaml").open(encoding="utf-8") as stream:
        metadata = yaml.safe_load(stream)
    assert len(model.names) == metadata["nc"] == 40
    assert [model.names[i] for i in range(40)] == metadata["names"], "Class order mismatch"
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = model.predict(frame, device="cpu", verbose=False, save=False)[0]
    assert result.orig_shape == (480, 640)
    assert result.boxes is not None
    assert np.isfinite(result.boxes.data.cpu().numpy()).all()
    with tempfile.TemporaryDirectory() as directory:
        image = Path(directory) / "input.png"
        output = Path(directory) / "output.png"
        video = Path(directory) / "input.avi"
        assert cv2.imwrite(str(image), frame)
        assert run(parse_args(["--image", str(image), "--output", str(output),
                               "--headless", "--device", "cpu"]), cv2, model) == 0
        assert cv2.imread(str(output)).shape == frame.shape
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (640, 480))
        try:
            assert writer.isOpened(), "Cannot create test video"
            for _ in range(3):
                writer.write(frame)
        finally:
            writer.release()
        assert run(parse_args(["--source", str(video), "--headless", "--device", "cpu"]),
                   cv2, model) == 0
    print("PASS: model loads; all 40 classes match YAML; finite predictions; image save; video EOF")
    print("Synthetic media only: this does not measure currency detection accuracy.")


if __name__ == "__main__":
    main()
