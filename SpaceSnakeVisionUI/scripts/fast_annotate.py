"""
轻量极速 YOLO 数据集标注工具 (基于 OpenCV，零外部复杂依赖)
功能：
- 读取 datasets/bootstrap/images/train/ 中的图片进行快速矩形框标注
- 鼠标拖拽画框，支持撤销、重画、上一张/下一张
- 自动保存为标准 YOLO 格式 (.txt) 到 datasets/bootstrap/labels/train/
- 支持加载已有标注继续编辑

快捷键说明：
  [鼠标左键拖拽] : 绘制检测框
  [数字键 0]     : 切换为类别 0 (黄色 - 冰红茶)
  [数字键 1]     : 切换为类别 1 (红色 - 农夫山泉)
  [数字键 2]     : 切换为类别 2 (蓝色 - 农夫山泉)
  [Z 键]         : 撤销当前图片上的最后一个框
  [C 键]         : 清除当前图片上的所有框
  [D / 空格 / 回车]: 保存当前图片标注并进入【下一张】
  [A 键]         : 返回【上一张】图片
  [Q / ESC]      : 保存并退出标注工具
"""

import os
import glob
import cv2

IMAGES_DIR = "datasets/bootstrap/images/train"
LABELS_DIR = "datasets/bootstrap/labels/train"
os.makedirs(LABELS_DIR, exist_ok=True)

# 类别定义与颜色配置 (BGR)
CLASSES = {
    0: ("yellow_tea", (0, 220, 255)),   # 黄色 (BGR)
    1: ("red_nongfu", (0, 0, 255)),     # 红色 (BGR)
    2: ("blue_nongfu", (255, 120, 0))   # 蓝色 (BGR)
}

# 全局交互状态
current_cls = 0
drawing = False
ix, iy = -1, -1
current_boxes = [] # [(cls_id, x1, y1, x2, y2)]
temp_box = None

def mouse_callback(event, x, y, flags, param):
    global ix, iy, drawing, current_boxes, temp_box, current_cls
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
        temp_box = None
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            temp_box = (ix, iy, x, y)
    elif event == cv2.EVENT_LBUTTONUP:
        if drawing:
            drawing = False
            x1, y1 = min(ix, x), min(iy, y)
            x2, y2 = max(ix, x), max(iy, y)
            # 过滤误触的微小框
            if abs(x2 - x1) > 8 and abs(y2 - y1) > 8:
                current_boxes.append((current_cls, x1, y1, x2, y2))
            temp_box = None

def load_existing_labels(txt_path, img_w, img_h):
    boxes = []
    if not os.path.exists(txt_path):
        return boxes
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                cls_id = int(parts[0])
                xc, yc, w, h = map(float, parts[1:])
                x1 = int((xc - w / 2) * img_w)
                y1 = int((yc - h / 2) * img_h)
                x2 = int((xc + w / 2) * img_w)
                y2 = int((yc + h / 2) * img_h)
                boxes.append((cls_id, x1, y1, x2, y2))
    return boxes

def save_labels(txt_path, boxes, img_w, img_h):
    with open(txt_path, "w", encoding="utf-8") as f:
        for cls_id, x1, y1, x2, y2 in boxes:
            xc = ((x1 + x2) / 2.0) / img_w
            yc = ((y1 + y2) / 2.0) / img_h
            w = (x2 - x1) / float(img_w)
            h = (y2 - y1) / float(img_h)
            f.write(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

def main():
    global current_cls, current_boxes, temp_box

    # 获取所有图片列表
    image_files = sorted(glob.glob(os.path.join(IMAGES_DIR, "*.jpg")) + 
                         glob.glob(os.path.join(IMAGES_DIR, "*.png")))
    if not image_files:
        print(f"错误: 在 {IMAGES_DIR} 中没有找到任何图片！请先运行 collect_raw.py 采集图片。")
        return

    print("=" * 60)
    print("【第二步：极简快速标注工具】")
    print(f"待标注图片总数: {len(image_files)}")
    print("操作指南：")
    print("  [鼠标拖拽]       : 绘制物体边界框")
    print("  [0 / 1 / 2]      : 切换类别 (0:黄色冰红茶, 1:红色农夫, 2:蓝色农夫)")
    print("  [Z 键]           : 撤销最后一个框")
    print("  [C 键]           : 清空当前图片所有框")
    print("  [D / 空格 / 回车]: 保存并进入【下一张】")
    print("  [A 键]           : 保存并返回【上一张】")
    print("  [Q / ESC]        : 保存并退出")
    print("=" * 60)

    window_name = "Fast YOLO Annotator"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    idx = 0
    while 0 <= idx < len(image_files):
        img_path = image_files[idx]
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        txt_path = os.path.join(LABELS_DIR, f"{base_name}.txt")

        img = cv2.imread(img_path)
        if img is None:
            idx += 1
            continue
        img_h, img_w = img.shape[:2]

        # 载入已有标注
        current_boxes = load_existing_labels(txt_path, img_w, img_h)

        while True:
            display = img.copy()

            # 绘制已有框
            for cls_id, x1, y1, x2, y2 in current_boxes:
                cls_name, color = CLASSES.get(cls_id, ("unknown", (255, 255, 255)))
                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                tag = f"{cls_id}:{cls_name}"
                cv2.putText(display, tag, (x1, max(y1 - 6, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            # 绘制当前正在拖拽的临时框
            if temp_box is not None:
                tx1, ty1, tx2, ty2 = temp_box
                cls_name, color = CLASSES.get(current_cls, ("unknown", (255, 255, 255)))
                cv2.rectangle(display, (min(tx1, tx2), min(ty1, ty2)), (max(tx1, tx2), max(ty1, ty2)), color, 1)

            # 顶部状态栏
            curr_name, curr_col = CLASSES.get(current_cls, ("unknown", (255, 255, 255)))
            cv2.putText(display, f"[{idx + 1}/{len(image_files)}] {base_name}.jpg", (15, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(display, f"Current Class: {current_cls} ({curr_name})", (15, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, curr_col, 2)
            cv2.putText(display, f"Boxes Count: {len(current_boxes)}", (15, 90), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            # 底部提示栏
            cv2.putText(display, "0:Yellow | 1:Red | 2:Blue | Z:Undo | C:Clear | D/SPACE:Next | A:Prev | Q:Quit", 
                        (15, img_h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

            cv2.imshow(window_name, display)
            key = cv2.waitKey(20) & 0xFF

            if key == ord('0'):
                current_cls = 0
            elif key == ord('1'):
                current_cls = 1
            elif key == ord('2'):
                current_cls = 2
            elif key == ord('z') or key == ord('Z'):
                if current_boxes:
                    current_boxes.pop()
            elif key == ord('c') or key == ord('C'):
                current_boxes.clear()
            elif key in [ord('d'), ord('D'), ord(' '), 13]: # 下一张 / 空格 / 回车
                save_labels(txt_path, current_boxes, img_w, img_h)
                idx += 1
                break
            elif key == ord('a') or key == ord('A'): # 上一张
                save_labels(txt_path, current_boxes, img_w, img_h)
                if idx > 0:
                    idx -= 1
                break
            elif key in [ord('q'), ord('Q'), 27]: # 退出
                save_labels(txt_path, current_boxes, img_w, img_h)
                print(f"标注已保存，退出工具。进度: [{idx + 1}/{len(image_files)}]")
                cv2.destroyAllWindows()
                return

    print("恭喜！所有样本均已完成标注！")
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
