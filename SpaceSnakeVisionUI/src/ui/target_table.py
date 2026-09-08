from __future__ import annotations

from typing import List, Optional
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHeaderView, QTableWidget, QTableWidgetItem


class TargetTableWidget(QTableWidget):
    targetSelected = Signal(str)

    def __init__(self) -> None:
        super().__init__(0, 7)
        self.setHorizontalHeaderLabels(["ID", "类别", "x (m)", "y (m)", "z (m)", "稳定度", "状态"])
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.itemSelectionChanged.connect(self._emit_selection)
        self._objects: List[Any] = []
        self._updating = False

    @staticmethod
    def _get_class_badge(class_name: str) -> tuple[str, Optional[str]]:
        name = (class_name or "").lower()
        if "yellow" in name or "tea" in name or name == "0":
            return f"🟡 {class_name}", "#FFD700"  # 金黄色
        elif "red" in name or "nongfu_red" in name or name == "1":
            return f"🔴 {class_name}", "#FF4D4F"  # 鲜红色
        elif "blue" in name or "nongfu_blue" in name or name == "2":
            return f"🔵 {class_name}", "#1890FF"  # 明蓝色
        return class_name, None

    def update_targets(self, objects, selected_id: Optional[str] = None) -> None:
        self._updating = True
        try:
            self._objects = list(objects)
            self.setRowCount(len(objects))
            selected_row = -1

            for row, obj in enumerate(objects):
                pose = getattr(obj, "pose_camera", None)
                pos = getattr(pose, "position", None) if pose else None

                x_str = f"{pos.x:+.3f}" if pos else "--"
                y_str = f"{pos.y:+.3f}" if pos else "--"
                z_str = f"{pos.z:+.3f}" if pos else (f"{obj.depth_m:.3f}" if getattr(obj, "depth_m", None) else "--")

                raw_cls = str(getattr(obj, "class_name", "--"))
                cls_display, cls_color = self._get_class_badge(raw_cls)

                vals = [
                    str(getattr(obj, "target_id", "--")),
                    cls_display,
                    x_str,
                    y_str,
                    z_str,
                    f"{getattr(obj, 'stability_score', 0.0):.2f}",
                    str(getattr(obj, "status", "UNKNOWN")),
                ]
                for col, val in enumerate(vals):
                    item = QTableWidgetItem(val)
                    if col == 1 and cls_color:
                        from PySide6.QtGui import QColor
                        item.setForeground(QColor(cls_color))
                    self.setItem(row, col, item)

                if selected_id and getattr(obj, "target_id", None) == selected_id:
                    selected_row = row

            if selected_row >= 0:
                self.selectRow(selected_row)
        finally:
            self._updating = False

    def _emit_selection(self) -> None:
        if self._updating:
            return
        row = self.currentRow()
        if 0 <= row < len(self._objects):
            target_id = getattr(self._objects[row], "target_id", None)
            if target_id:
                self.targetSelected.emit(target_id)
