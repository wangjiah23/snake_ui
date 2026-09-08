"""
D405 原始图片采集脚本 (用于制作小批量预训练数据集)
功能：
- 实时预览 D405 彩色画面
- 按【空格键】拍摄单张
- 按【C 键】开启/关闭自动连拍 (每隔 0.8 秒自动存一张，方便转动或移动泡沫块)
- 按【Q 键】退出
所有图片自动保存至 datasets/bootstrap/images/train/
"""

import os
import sys
import time
import cv2

# 导入项目自带的 D405 相机驱动
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.camera.realsense_d405 import RealSenseD405Camera

# 保存路径配置
OUTPUT_DIR = "datasets/bootstrap/images/train"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def main():
    print("=" * 50)
    print("【第一步：D405 原始图片采集】")
    print(f"图片保存目录: {OUTPUT_DIR}")
    print("操作指南：")
    print("  [空格键 (SPACE)] : 手动抓拍一张")
    print("  [C 键]           : 开启 / 关闭自动连拍 (间隔 0.8s)")
    print("  [Q 键]           : 保存并退出")
    print("建议：拍摄 30~50 张即可，包含红、蓝、黄三种泡沫块单放、叠放、并排、远近不同角度。")
    print("=" * 50)

    # 初始化相机
    camera = RealSenseD405Camera()
    camera.start()
    time.sleep(1.0)  # 预热

    count = len([f for f in os.listdir(OUTPUT_DIR) if f.endswith(('.jpg', '.png'))])
    auto_mode = False
    last_auto_time = 0
    auto_interval = 0.8  # 连拍间隔（秒）

    try:
        while True:
            frame_data = camera.read()
            frame = frame_data.color_image
            if frame is None or frame.size == 0:
                time.sleep(0.05)
                continue

            current_time = time.time()
            display = frame.copy()
            H, W = display.shape[:2]

            # 处理自动连拍
            if auto_mode and (current_time - last_auto_time >= auto_interval):
                img_name = f"raw_{int(current_time * 1000)}.jpg"
                img_path = os.path.join(OUTPUT_DIR, img_name)
                cv2.imwrite(img_path, frame)
                count += 1
                last_auto_time = current_time
                print(f"[连拍] 已保存第 {count} 张: {img_name}")

            # 界面 HUD 显示
            status_text = f"Mode: {'AUTO CAPTURING' if auto_mode else 'MANUAL (Press SPACE)'}"
            status_color = (0, 0, 255) if auto_mode else (0, 255, 0)
            cv2.putText(display, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
            cv2.putText(display, f"Saved Count: {count} (Target: 30-50)", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            cv2.putText(display, "SPACE: Shoot | C: Toggle Auto | Q: Quit", (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            cv2.imshow("D405 Raw Collector", display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord(' '):  # 手动拍摄
                img_name = f"raw_{int(time.time() * 1000)}.jpg"
                img_path = os.path.join(OUTPUT_DIR, img_name)
                cv2.imwrite(img_path, frame)
                count += 1
                print(f"[单拍] 已保存第 {count} 张: {img_name}")
            elif key == ord('c') or key == ord('C'):
                auto_mode = not auto_mode
                last_auto_time = time.time()
                print(f"自动连拍已{'开启' if auto_mode else '关闭'}")
            elif key == ord('q') or key == ord('Q') or key == 27:
                print(f"\n采集完成，共收集 {count} 张图片！")
                break

    finally:
        camera.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
