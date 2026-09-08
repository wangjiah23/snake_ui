import argparse
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from .app import create_main_window


def ensure_data_dirs(root: Path) -> None:
    for rel in ("data/outbox", "data/inbox", "data/logs", "data/recordings", "data/samples"):
        (root / rel).mkdir(parents=True, exist_ok=True)

    # 启动时清空 outbox/inbox 中的残留指令与状态文件，避免控制端重复执行旧指令
    for clean_dir in ("data/outbox", "data/inbox"):
        d = root / clean_dir
        removed = 0
        for f in d.iterdir():
            if f.is_file() and f.suffix in (".json", ".done", ".bad"):
                f.unlink()
                removed += 1
        if removed:
            print(f"[CLEANUP] 已清理 {clean_dir}/ 中 {removed} 个历史残留文件")


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    default_model = "models/marker_targets_best.pt"
    default_detector = "yolo_marker"

    # 优先检测是否存在用户最新训练的泡沫目标模型
    if (project_root / "models" / "foam_final_best.pt").exists():
        default_model = "models/foam_final_best.pt"
        default_detector = "yolo"
    elif (project_root / "models" / "foam_v1_best.pt").exists():
        default_model = "models/foam_v1_best.pt"
        default_detector = "yolo"

    parser = argparse.ArgumentParser(description="SpaceSnakeVisionUI")
    parser.add_argument("--camera", choices=["mock", "d405"], default="mock")
    parser.add_argument("--bridge", choices=["file", "websocket", "ros2"], default="file")
    parser.add_argument("--detector", choices=["auto", "yolo", "aruco", "mock", "marker", "yolo_marker"], default=default_detector)
    parser.add_argument("--yolo-model", default=default_model, help="YOLO model path or model name")
    parser.add_argument("--yolo-conf", type=float, default=0.35, help="YOLO confidence threshold")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    print(f"[VISION CONFIG] 当前检测器模式: {args.detector}, 加载模型: {args.yolo_model}")
    ensure_data_dirs(project_root)
    app = QApplication(sys.argv)
    window = create_main_window(
        project_root=project_root,
        camera_mode=args.camera,
        bridge_mode=args.bridge,
        detector_mode=args.detector,
        yolo_model=args.yolo_model,
        yolo_conf=args.yolo_conf,
    )
    window.show()
    return app.exec()
