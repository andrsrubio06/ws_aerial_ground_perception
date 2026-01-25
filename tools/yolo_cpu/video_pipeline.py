#!/usr/bin/env python3
"""Simple pipeline: record a short video, run YOLOv7/YOLOv8 on it, save annotated frames/video."""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
IMG_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def open_capture(source: str, backend: str):
    if source.isdigit():
        idx = int(source)
        if backend == "v4l2":
            return cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if backend == "gstreamer":
            return cv2.VideoCapture(idx, cv2.CAP_GSTREAMER)
        if backend == "any":
            return cv2.VideoCapture(idx)
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(idx)
        return cap
    if backend in {"gstreamer", "auto"}:
        cap = cv2.VideoCapture(source, cv2.CAP_GSTREAMER)
        if cap.isOpened():
            return cap
    return cv2.VideoCapture(source)


def record_video(args):
    out = Path(args.out)
    if not out.is_absolute():
        out = (BASE_DIR / out) if not str(out).startswith(str(BASE_DIR)) else Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    cap = open_capture(args.device, args.backend)
    if not cap.isOpened():
        raise SystemExit("camera open failed")
    if args.width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if args.fps:
        cap.set(cv2.CAP_PROP_FPS, args.fps)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or args.fps or 30

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, fps, (w, h))

    t_end = time.time() + args.seconds
    frames = 0
    while time.time() < t_end:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        frames += 1
        if args.show:
            cv2.imshow("record", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()

    print(f"saved: {out} (frames={frames}, size={w}x{h}, fps={fps})")

def record_from_ros(args):
    try:
        import rospy
        from sensor_msgs.msg import Image, CompressedImage
        from cv_bridge import CvBridge
    except Exception as e:
        raise SystemExit(
            "ROS deps missing. Run with system Python after sourcing ROS:\n"
            "  source /opt/ros/noetic/setup.bash\n"
            "  python3 tools/yolo_cpu/video_pipeline.py rosrecord --topic /rgb/image\n"
            f"(Import error: {e})"
        )

    out = Path(args.out)
    if not out.is_absolute():
        out = (BASE_DIR / out) if not str(out).startswith(str(BASE_DIR)) else Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    bridge = CvBridge()
    writer = None
    start_time = None
    frames = 0

    def init_writer(frame):
        nonlocal writer
        h, w = frame.shape[:2]
        fps = args.fps if args.fps else 30
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    def handle_frame(frame):
        nonlocal start_time, frames
        if start_time is None:
            start_time = time.time()
        if time.time() - start_time >= args.seconds:
            rospy.signal_shutdown("recording complete")
            return
        if writer is None:
            init_writer(frame)
        writer.write(frame)
        frames += 1

    def cb_raw(msg):
        try:
            frame = bridge.imgmsg_to_cv2(msg, desired_encoding=args.encoding)
        except Exception as e:
            rospy.logwarn(f"cv_bridge error: {e}")
            return
        handle_frame(frame)

    def cb_compressed(msg):
        try:
            np_arr = np.frombuffer(msg.data, dtype=np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        except Exception as e:
            rospy.logwarn(f"decode error: {e}")
            return
        if frame is None:
            return
        handle_frame(frame)

    rospy.init_node("ros_video_recorder", anonymous=True)
    if args.compressed:
        rospy.Subscriber(args.topic, CompressedImage, cb_compressed, queue_size=1)
    else:
        rospy.Subscriber(args.topic, Image, cb_raw, queue_size=1)
    rospy.loginfo(f"Recording from {args.topic} for {args.seconds}s -> {out}")
    rospy.spin()

    if writer is not None:
        writer.release()
    print(f"saved: {out} (frames={frames})")


def draw_box(img, box, label, color=(0, 255, 0)):
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    if label:
        cv2.putText(img, label, (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def run_yolov8(args):
    from ultralytics import YOLO

    video = Path(args.video)
    if not video.is_absolute():
        video = BASE_DIR / video
    if not video.exists():
        raise SystemExit(f"video not found: {video}")

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = BASE_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(args.weights))
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit("video open failed")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    out_video = out_dir / "annotated.mp4"
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        results = model.predict(frame, imgsz=args.imgsz, conf=args.conf, device="cpu", verbose=False)
        if results:
            r0 = results[0]
            boxes = r0.boxes
            if boxes is not None and boxes.xyxy is not None:
                xyxy = boxes.xyxy.cpu().numpy()
                conf = boxes.conf.cpu().numpy() if boxes.conf is not None else None
                cls = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else None
                names = r0.names if hasattr(r0, "names") else {}
                for idx, box in enumerate(xyxy):
                    label = ""
                    if cls is not None:
                        c = int(cls[idx])
                        name = names.get(c, str(c))
                        label = f"{name}" if conf is None else f"{name} {conf[idx]:.2f}"
                    draw_box(frame, box, label)
        writer.write(frame)
        if args.save_every and i % args.save_every == 0:
            cv2.imwrite(str(frames_dir / f"frame_{i:06d}.jpg"), frame)
        if args.show:
            cv2.imshow("yolov8", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
        i += 1

    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()

    print(f"saved: {out_video} and {frames_dir}")


def run_yolov7(args):
    video = Path(args.video)
    if not video.is_absolute():
        video = BASE_DIR / video
    if not video.exists():
        raise SystemExit(f"video not found: {video}")

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = BASE_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    yolov7_dir = Path(args.yolov7_dir)
    if not yolov7_dir.is_absolute():
        yolov7_dir = (BASE_DIR / yolov7_dir).resolve()
    if str(yolov7_dir) not in sys.path:
        sys.path.insert(0, str(yolov7_dir))

    from models.experimental import attempt_load
    from utils.datasets import letterbox
    from utils.general import check_img_size, non_max_suppression
    import torch

    device = torch.device("cpu")
    model = attempt_load(str(args.weights), map_location=device)
    model.eval()
    torch.set_grad_enabled(False)
    stride = int(model.stride.max())
    imgsz = check_img_size(args.imgsz, s=stride)
    names = model.names if hasattr(model, "names") else {}
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit("video open failed")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    out_video = out_dir / "annotated.mp4"
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        img = letterbox(frame, imgsz, stride=stride)[0]
        img = img[:, :, ::-1].transpose(2, 0, 1)
        img = np.ascontiguousarray(img)
        img = torch.from_numpy(img).to(device).float() / 255.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        with torch.no_grad():
            pred = model(img)[0]
        dets = non_max_suppression(pred, args.conf, args.iou)
        det = dets[0] if dets else None
        if det is not None and len(det):
            for *xyxy, conf, cls in det.tolist():
                name = names.get(int(cls), str(int(cls)))
                label = f"{name} {conf:.2f}"
                draw_box(frame, xyxy, label)

        writer.write(frame)
        if args.save_every and i % args.save_every == 0:
            cv2.imwrite(str(frames_dir / f"frame_{i:06d}.jpg"), frame)
        if args.show:
            cv2.imshow("yolov7", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
        i += 1

    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()

    print(f"saved: {out_video} and {frames_dir}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    rec = sub.add_parser("record")
    rec.add_argument("--out", default="videos/clip.mp4")
    rec.add_argument("--device", default="0")
    rec.add_argument("--seconds", type=int, default=10)
    rec.add_argument("--width", type=int, default=640)
    rec.add_argument("--height", type=int, default=480)
    rec.add_argument("--fps", type=int, default=30)
    rec.add_argument("--backend", default="auto", choices=["auto", "v4l2", "gstreamer", "any"])
    rec.add_argument("--show", action="store_true")

    y7 = sub.add_parser("yolov7")
    y7.add_argument("--video", required=True)
    y7.add_argument("--out", default="runs/yolov7")
    y7.add_argument("--weights", default=str(BASE_DIR / "weights/yolov7-tiny.pt"))
    y7.add_argument("--imgsz", type=int, default=320)
    y7.add_argument("--conf", type=float, default=0.5)
    y7.add_argument("--iou", type=float, default=0.45)
    y7.add_argument("--save-every", type=int, default=10)
    y7.add_argument("--yolov7-dir", default=str(BASE_DIR / "yolov7"))
    y7.add_argument("--show", action="store_true")

    y8 = sub.add_parser("yolov8")
    y8.add_argument("--video", required=True)
    y8.add_argument("--out", default="runs/yolov8")
    y8.add_argument("--weights", default=str(BASE_DIR / "weights/yolov8n.pt"))
    y8.add_argument("--imgsz", type=int, default=320)
    y8.add_argument("--conf", type=float, default=0.5)
    y8.add_argument("--save-every", type=int, default=10)
    y8.add_argument("--show", action="store_true")

    rros = sub.add_parser("rosrecord")
    rros.add_argument("--topic", default="/rgb/image")
    rros.add_argument("--out", default="videos/clip_ros.mp4")
    rros.add_argument("--seconds", type=int, default=10)
    rros.add_argument("--fps", type=int, default=30)
    rros.add_argument("--encoding", default="bgr8")
    rros.add_argument("--compressed", action="store_true", help="Subscribe to /image/compressed")

    args = ap.parse_args()
    if args.cmd == "record":
        record_video(args)
    elif args.cmd == "rosrecord":
        record_from_ros(args)
    elif args.cmd == "yolov7":
        run_yolov7(args)
    elif args.cmd == "yolov8":
        run_yolov8(args)


if __name__ == "__main__":
    main()
