"""
智能辅助自动打标脚本 (基于 V1 预训练模型)
功能：
1. 优先加载本地训练的 models/foam_v1_best.pt (专用于黄色/红色/蓝色泡沫块)
2. 识别精准、稳定、不再漂移，且支持多目标同时识别打标
3. 支持【手动按键保存】和【高置信度自动连续采集】
4. 数据保存至 datasets/auto_collect/ (包含 images/train 和 labels/train)
"""

import os
import sys
import time
import cv2
from ultralytics import YOLO

# 导入项目自带的 D405 相机驱动
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.camera.realsense_d405 import RealSenseD405Camera

# 保存路径配置
SAVE_DIR = "datasets/auto_collect"
os.makedirs(f"{SAVE_DIR}/images/train", exist_ok=True)
os.makedirs(f"{SAVE_DIR}/labels/train", exist_ok=True)

# 类别定义与颜色配置 (BGR)
CLASSES = {
    0: ("yellow_tea", (0, 220, 255)),   # 黄色
    1: ("red_nongfu", (0, 0, 255)),     # 红色
    2: ("blue_nongfu", (255, 120, 0))   # 蓝色
}

def main():
    print("=" * 60)
    print("【第四步：基于 V1 模型的精准多目标自动打标】")
    print("=" * 60)

    # 1. 检查并选择模型权重
    custom_model_path = os.path.join("models", "foam_v1_best.pt")
    if os.path.exists(custom_model_path):
        print(f"✅ 成功检测到专用微调模型: {custom_model_path}")
        print("  -> 模型将精准识别红/黄/蓝泡沫块，框稳定不漂移！")
        model = YOLO(custom_model_path)
        is_custom = True
    else:
        print("⚠️ 未检测到 models/foam_v1_best.pt！")
        print("  -> 建议流程：先运行 collect_raw.py 采图 -> fast_annotate.py 标注 -> train_bootstrap.py 预训练")
        print("  -> 正在回退加载基础 yolo11n.pt ...")
        model = YOLO("yolo11n.pt")
        is_custom = False

    # 2. 打开 D405 相机
    print("\n正在启动 D405 相机...")
    cap = RealSenseD405Camera()
    cap.start()
    time.sleep(1.0) # 预热相机

    print("\n操作说明：")
    print("  [S 键] : 保存当前画面的图像及所有目标的检测标签")
    print("  [C 键] : 开启/关闭【自动连拍采集】(检测到稳定目标时每隔 1 秒自动存一张)")
    print("  [Q 键] : 退出")

    count = len([f for f in os.listdir(f"{SAVE_DIR}/images/train") if f.endswith(('.jpg', '.png'))])
    auto_capture = False
    last_capture_time = 0
    capture_interval = 1.0  # 自动采集间隔（秒）

    try:
        while True:
            frame_data = cap.read()
            frame = frame_data.color_image
            if frame is None or frame.size == 0:
                time.sleep(0.05)
                continue

            H, W, _ = frame.shape
            display = frame.copy()

            # 推理检测 (置信度阈值设为 0.45)
            results = model(frame, conf=0.45, verbose=False)
            
            detected_boxes = [] # [(cls_id, conf, [xc, yc, w, h], [x1, y1, x2, y2])]

            if len(results[0].boxes) > 0:
                for box in results[0].boxes:
                    cls_id = int(box.cls[0].item()) if is_custom else 0
                    conf = float(box.conf[0].item())
                    xc, yc, w, h = box.xywhn[0].tolist()
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                    # 仅保留我们的三类目标 (0, 1, 2)
                    if cls_id in CLASSES or not is_custom:
                        detected_boxes.append((cls_id, conf, [xc, yc, w, h], [x1, y1, x2, y2]))

            # 画面绘制
            for cls_id, conf, xywhn, (x1, y1, x2, y2) in detected_boxes:
                cls_name, color = CLASSES.get(cls_id, ("target", (0, 255, 0)))
                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                label_text = f"{cls_id}:{cls_name} {conf:.2f}"
                cv2.putText(display, label_text, (x1, max(y1 - 6, 20)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # 状态 HUD
            now = time.time()
            mode_text = "AUTO CAPTURING" if auto_capture else "MANUAL (Press S)"
            mode_color = (0, 0, 255) if auto_capture else (0, 255, 0)
            cv2.putText(display, f"Mode: {mode_text}", (20, 35), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, mode_color, 2)
            cv2.putText(display, f"Detected Objects: {len(detected_boxes)} | Total Saved: {count}", 
                        (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(display, "S: Save | C: Auto Toggle | Q: Quit", (20, H - 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            cv2.imshow("Smart Auto Labeler", display)

            # 触发保存条件 (手动按 S 或 自动连拍且检测到有效目标)
            key = cv2.waitKey(1) & 0xFF
            should_save = False

            if key == ord('s') or key == ord('S'):
                if len(detected_boxes) > 0:
                    should_save = True
                else:
                    print("未检测到目标，无法保存！请调整物体位置。")

            elif key == ord('c') or key == ord('C'):
                auto_capture = not auto_capture
                last_capture_time = time.time()
                print(f"自动采集模式已{'开启' if auto_capture else '关闭'}")

            elif key == ord('q') or key == ord('Q') or key == 27:
                break

            if auto_capture and len(detected_boxes) > 0 and (now - last_capture_time >= capture_interval):
                should_save = True
                last_capture_time = now

            if should_save:
                timestamp = int(time.time() * 1000)
                img_name = f"auto_{timestamp}"
                
                # 1. 保存原图
                cv2.imwrite(f"{SAVE_DIR}/images/train/{img_name}.jpg", frame)

                # 2. 保存标签文件 (写入所有检测到的物体)
                with open(f"{SAVE_DIR}/labels/train/{img_name}.txt", "w", encoding="utf-8") as f:
                    for cls_id, conf, (xc, yc, w, h), _ in detected_boxes:
                        f.write(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

                count += 1
                print(f"[保存成功 #{count}] -> {img_name}.jpg (包含 {len(detected_boxes)} 个目标)")

    finally:
        cap.stop()
        cv2.destroyAllWindows()
        print(f"\n打标结束！本次总计保存 {count} 个样本到 {SAVE_DIR}。")

if __name__ == "__main__":
    main()
