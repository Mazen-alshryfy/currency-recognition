"""Local currency detection using YOLO and OpenCV."""

import argparse
import logging
from pathlib import Path
import sys
import time

LOGGER = logging.getLogger("currency_recognition")
DEFAULT_MODEL = Path(__file__).resolve().with_name("best.pt")
WINDOW_NAME = "Currency Recognition - AI"


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def confidence_value(value):
    number = float(value)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("must be greater than 0 and at most 1")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--source", help="camera index or local video path (default: 0)")
    sources.add_argument("--image", type=Path, help="detect a single local image")
    parser.add_argument("--output", type=Path, help="annotated image destination (requires --image)")
    parser.add_argument("--confidence", type=confidence_value, default=0.5)
    parser.add_argument("--imgsz", type=positive_int, default=640)
    parser.add_argument("--device", default=None, help="e.g. cpu or 0 for GPU")
    parser.add_argument("--backend", choices=("auto", "msmf", "dshow"), default="auto")
    parser.add_argument("--flip-vertical", action="store_true")
    parser.add_argument("--flip-horizontal", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-frames", type=positive_int)
    parser.add_argument("--max-read-failures", type=positive_int, default=30)
    args = parser.parse_args(argv)
    if args.output and not args.image:
        parser.error("--output requires --image")
    if args.source is None:
        args.source = "0"
    return args


def transform_frame(cv2, frame, args):
    if args.flip_vertical or args.flip_horizontal:
        code = -1 if args.flip_vertical and args.flip_horizontal else (0 if args.flip_vertical else 1)
        return cv2.flip(frame, code)
    return frame


def open_capture(cv2, source, backend):
    backends = {"auto": cv2.CAP_ANY, "msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW}
    camera = isinstance(source, int)
    capture = cv2.VideoCapture(source, backends[backend] if camera else cv2.CAP_ANY)
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open source: {source}. Check camera permissions/index or video path.")
        if camera:
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return capture
    except Exception:
        capture.release()
        raise


def annotate(cv2, model, frame, args):
    frame = transform_frame(cv2, frame, args)
    started = time.perf_counter()
    results = model.predict(source=frame, conf=args.confidence, imgsz=args.imgsz,
                            device=args.device, verbose=False, save=False)
    elapsed = time.perf_counter() - started
    annotated = results[0].plot() if results else frame.copy()
    return annotated, elapsed


def run(args, cv2, model):
    capture = None
    try:
        if args.image:
            frame = cv2.imread(str(args.image))
            if frame is None:
                raise RuntimeError(f"Cannot read image: {args.image}")
            annotated, elapsed = annotate(cv2, model, frame, args)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(args.output), annotated):
                    raise RuntimeError(f"Cannot save image: {args.output}")
                LOGGER.info("Saved %s", args.output)
            LOGGER.info("Image processed in %.3fs", elapsed)
            if not args.headless:
                cv2.imshow(WINDOW_NAME, annotated)
                cv2.waitKey(0)
            return 0

        source = int(args.source) if args.source.isdecimal() else str(Path(args.source).resolve())
        camera = isinstance(source, int)
        if not camera and not Path(source).is_file():
            raise RuntimeError(f"Video file not found: {source}")
        capture = open_capture(cv2, source, args.backend)
        LOGGER.info("Running. Q/Esc: quit; R: reopen camera")
        failures = processed = 0
        started = time.perf_counter()
        while True:
            success, frame = capture.read()
            if not success or frame is None:
                if not camera:
                    if processed == 0:
                        raise RuntimeError("Video contains no readable frames")
                    break
                failures += 1
                if failures >= args.max_read_failures:
                    raise RuntimeError("Camera stopped delivering frames. Reconnect it and restart.")
                if not args.headless and (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
                time.sleep(0.05)
                continue
            failures = 0
            annotated, elapsed = annotate(cv2, model, frame, args)
            processed += 1
            fps = processed / max(time.perf_counter() - started, 1e-9)
            if not args.headless:
                cv2.putText(annotated, f"FPS: {fps:.1f} | YOLO: {elapsed * 1000:.0f}ms",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow(WINDOW_NAME, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("r") and camera:
                    capture.release()
                    capture = open_capture(cv2, source, args.backend)
            if args.max_frames and processed >= args.max_frames:
                break
        LOGGER.info("Processed %d frames", processed)
        return 0
    finally:
        if capture is not None:
            capture.release()
        if not args.headless:
            cv2.destroyAllWindows()


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if not args.model.is_file():
        LOGGER.error("Model not found: %s", args.model.resolve())
        return 1
    try:
        import cv2
        from ultralytics import YOLO

        model = YOLO(str(args.model))
        LOGGER.info("Loaded %d classes", len(model.names))
        return run(args, cv2, model)
    except ImportError as exc:
        LOGGER.error("Missing dependency (%s). Run: python -m pip install -r requirements.txt", exc)
        return 1
    except KeyboardInterrupt:
        LOGGER.info("Stopped by user")
        return 130
    except Exception as exc:
        LOGGER.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
