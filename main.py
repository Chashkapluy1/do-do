"""
main.py — Прототип системы детекции уборки столиков по видео .

Архитектура:
    - PersonDetector:     обёртка над YOLOv8 с трекингом (BoT-SORT)
    - TableStateTracker:  конечный автомат состояний столика с debounce
    - OverlayRenderer:    отрисовка bbox, HUD, легенды
    - ReportGenerator:    аналитика (median, std, min/max) + текстовый отчёт
    - VideoProcessor:     оркестратор пайплайна

Использование:
    python main.py --video "видео 1.mp4"
    python main.py --video "видео 1.mp4" --roi 1080,400,520,380 --output result.mp4
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("table_detector")



class TableState(Enum):
    """Состояния столика."""
    EMPTY = "EMPTY"
    APPROACH = "APPROACH"
    OCCUPIED = "OCCUPIED"


# Цвета BGR
STATE_COLORS: dict[TableState, tuple[int, int, int]] = {
    TableState.EMPTY:    (0, 200, 0),
    TableState.APPROACH: (0, 165, 255),
    TableState.OCCUPIED: (0, 0, 220),
}

STATE_LABELS_RU: dict[TableState, str] = {
    TableState.EMPTY:    "ПУСТО",
    TableState.APPROACH: "ПОДХОД",
    TableState.OCCUPIED: "ЗАНЯТО",
}

PERSON_CLS_ID = 0  # COCO class: person



@dataclass
class Detection:
    """Один обнаруженный человек."""
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    track_id: Optional[int] = None

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def area(self) -> int:
        return (self.x2 - self.x1) * (self.y2 - self.y1)


@dataclass
class TableEvent:
    """Одно зафиксированное событие."""
    frame_num: int
    timestamp_sec: float
    event: str
    track_ids: list[int] = field(default_factory=list)
    delay_after_empty: Optional[float] = None



def iou_with_roi(det: Detection, roi: tuple[int, int, int, int]) -> float:
    """Вычисляет IoU (Intersection over Union) bbox детекции с зоной ROI."""
    rx, ry, rw, rh = roi
    rx2, ry2 = rx + rw, ry + rh

    inter_x1 = max(det.x1, rx)
    inter_y1 = max(det.y1, ry)
    inter_x2 = min(det.x2, rx2)
    inter_y2 = min(det.y2, ry2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    if inter_area == 0:
        return 0.0

    union_area = det.area + rw * rh - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def intersection_over_detection(det: Detection, roi: tuple[int, int, int, int]) -> float:
    """Доля площади bbox детекции, попадающая в ROI."""
    rx, ry, rw, rh = roi
    rx2, ry2 = rx + rw, ry + rh

    inter_x1 = max(det.x1, rx)
    inter_y1 = max(det.y1, ry)
    inter_x2 = min(det.x2, rx2)
    inter_y2 = min(det.y2, ry2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    return inter_area / det.area if det.area > 0 else 0.0


def select_roi(frame: np.ndarray, roi_str: Optional[str]) -> tuple[int, int, int, int]:
    """Выбор ROI: из CLI-аргумента или интерактивно через cv2.selectROI."""
    if roi_str:
        try:
            x, y, w, h = map(int, roi_str.split(","))
            if w > 0 and h > 0:
                log.info("ROI задан вручную: x=%d, y=%d, w=%d, h=%d", x, y, w, h)
                return x, y, w, h
        except ValueError:
            log.warning("Некорректный формат --roi '%s'. Открываю окно выбора.", roi_str)

    log.info("Выберите зону столика на кадре и нажмите ENTER/SPACE. Отмена — C.")
    roi = cv2.selectROI("Выберите зону столика", frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow("Выберите зону столика")
    x, y, w, h = roi
    if w == 0 or h == 0:
        log.error("ROI не выбран. Завершение.")
        sys.exit(1)
    log.info("ROI выбран: x=%d, y=%d, w=%d, h=%d", x, y, w, h)
    return x, y, w, h



class PersonDetector:
    """Обёртка над YOLOv8 с поддержкой трекинга (BoT-SORT)."""

    def __init__(self, model_path: str = "yolov8n.pt", conf: float = 0.40):
        log.info("Загрузка модели %s (conf=%.2f)...", model_path, conf)
        self.model = YOLO(model_path)
        self.conf = conf
        self._track_available = True

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Запускает трекинг; при ошибке откатывается на обычную детекцию."""
        if self._track_available:
            try:
                results = self.model.track(
                    frame,
                    classes=[PERSON_CLS_ID],
                    conf=self.conf,
                    persist=True,
                    verbose=False,
                )
                return self._parse(results, with_track=True)
            except Exception as exc:
                log.warning("Трекинг недоступен (%s), переключаюсь на детекцию.", exc)
                self._track_available = False

        results = self.model(
            frame,
            classes=[PERSON_CLS_ID],
            conf=self.conf,
            verbose=False,
        )
        return self._parse(results, with_track=False)

    @staticmethod
    def _parse(results, *, with_track: bool) -> list[Detection]:
        detections: list[Detection] = []
        for r in results:
            if r.boxes is None:
                continue
            for i, box in enumerate(r.boxes):
                cls = int(box.cls[0])
                if cls != PERSON_CLS_ID:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                tid = None
                if with_track and r.boxes.id is not None:
                    tid = int(r.boxes.id[i])
                detections.append(Detection(x1, y1, x2, y2, conf, tid))
        return detections



class TableStateTracker:
    """
    Конечный автомат состояний столика с:
    - IoU-фильтрацией (вместо наивного центра bbox)
    - Debounce (антидрожание)
    - Фильтрацией «проходящих мимо» по длительности нахождения в ROI
    - Трекингом ID людей в зоне
    """

    def __init__(
        self,
        roi: tuple[int, int, int, int],
        fps: float,
        iou_threshold: float = 0.05,
        intersection_threshold: float = 0.25,
        debounce_frames: int = 10,
        approach_duration_sec: float = 2.0,
        min_occupied_sec: float = 3.0,
    ):
        self.roi = roi
        self.fps = fps
        self.iou_threshold = iou_threshold
        self.intersection_threshold = intersection_threshold
        self.debounce_frames = debounce_frames
        self.approach_duration_sec = approach_duration_sec
        self.min_occupied_sec = min_occupied_sec

        self.state = TableState.EMPTY
        self.events: list[TableEvent] = []
        self.track_ids_in_roi: set[int] = set()

        self._debounce_counter = 0
        self._pending_raw = TableState.EMPTY
        self._approach_end_frame = -1
        self._last_empty_ts = 0.0
        self._occupied_start_frame = -1

    def persons_in_roi(self, detections: list[Detection]) -> list[Detection]:
        """Фильтрует людей, реально находящихся в зоне столика."""
        result: list[Detection] = []
        for d in detections:
            iod = intersection_over_detection(d, self.roi)
            iou = iou_with_roi(d, self.roi)
            if iod >= self.intersection_threshold or iou >= self.iou_threshold:
                result.append(d)
        return result

    def update(self, frame_num: int, detections: list[Detection]) -> TableState:
        """Обновляет автомат на основе детекций текущего кадра."""
        ts = frame_num / self.fps
        in_roi = self.persons_in_roi(detections)
        detected = len(in_roi) > 0

        # Обновляем множество track_id в зоне
        self.track_ids_in_roi = {
            d.track_id for d in in_roi if d.track_id is not None
        }

        raw = TableState.OCCUPIED if detected else TableState.EMPTY

        # Не прерываем APPROACH раньше таймера
        if self.state == TableState.APPROACH and frame_num < self._approach_end_frame:
            raw = TableState.APPROACH

        # ── Debounce ──
        if raw != self.state:
            if raw == self._pending_raw:
                self._debounce_counter += 1
            else:
                self._pending_raw = raw
                self._debounce_counter = 1

            if self._debounce_counter >= self.debounce_frames:
                self._transition(frame_num, ts, self._pending_raw, in_roi)
                self._debounce_counter = 0
        else:
            self._debounce_counter = 0
            self._pending_raw = raw

        # Авто-выход из APPROACH → OCCUPIED
        if self.state == TableState.APPROACH and frame_num >= self._approach_end_frame:
            self.state = TableState.OCCUPIED
            self._occupied_start_frame = frame_num
            self.events.append(TableEvent(
                frame_num=frame_num,
                timestamp_sec=ts,
                event="TABLE_OCCUPIED",
                track_ids=list(self.track_ids_in_roi),
            ))

        return self.state

    def _transition(
        self, frame_num: int, ts: float, new_state: TableState, in_roi: list[Detection],
    ) -> None:
        tids = [d.track_id for d in in_roi if d.track_id is not None]

        if new_state == TableState.EMPTY and self.state != TableState.EMPTY:
            # Фильтрация шума: если стол был «занят» менее min_occupied_sec — игнорируем
            if self.state == TableState.OCCUPIED and self._occupied_start_frame > 0:
                occupied_dur = (frame_num - self._occupied_start_frame) / self.fps
                if occupied_dur < self.min_occupied_sec:
                    log.debug(
                        "Кадр %d: ретроактивная очистка кратковременного присутствия "
                        "(%.1f с < %.1f с)",
                        frame_num, occupied_dur, self.min_occupied_sec,
                    )
                    # Ретроактивно удаляем APPROACH и TABLE_OCCUPIED от этого эпизода
                    self._rollback_brief_episode()
                    self.state = TableState.EMPTY
                    self._occupied_start_frame = -1
                    return

            self._last_empty_ts = ts
            self.events.append(TableEvent(
                frame_num=frame_num, timestamp_sec=ts,
                event="TABLE_EMPTY", track_ids=tids,
            ))
            self.state = TableState.EMPTY
            self._occupied_start_frame = -1

        elif new_state == TableState.OCCUPIED and self.state == TableState.EMPTY:
            delay = ts - self._last_empty_ts if self._last_empty_ts > 0 else None
            self.state = TableState.APPROACH
            self._approach_end_frame = frame_num + int(self.approach_duration_sec * self.fps)
            self.events.append(TableEvent(
                frame_num=frame_num, timestamp_sec=ts,
                event="PERSON_APPROACH", track_ids=tids,
                delay_after_empty=delay,
            ))

        elif new_state == TableState.OCCUPIED and self.state == TableState.APPROACH:
            self.state = TableState.OCCUPIED
            self._occupied_start_frame = frame_num
            self.events.append(TableEvent(
                frame_num=frame_num, timestamp_sec=ts,
                event="TABLE_OCCUPIED", track_ids=tids,
            ))

        elif new_state == TableState.OCCUPIED:
            self.state = TableState.OCCUPIED
            self._occupied_start_frame = frame_num
            self.events.append(TableEvent(
                frame_num=frame_num, timestamp_sec=ts,
                event="TABLE_OCCUPIED", track_ids=tids,
            ))

        else:
            self.state = new_state

    def _rollback_brief_episode(self) -> None:
        """Удаляет из журнала события последнего кратковременного эпизода.

        Когда фильтр min_occupied_sec срабатывает, уже записанные APPROACH и
        TABLE_OCCUPIED от этого эпизода — ложные. Удаляем их ретроактивно,
        чтобы журнал содержал только значимые события.
        """
        # Идём с конца и удаляем APPROACH/TABLE_OCCUPIED до предыдущего TABLE_EMPTY
        while self.events:
            last = self.events[-1]
            if last.event in ("PERSON_APPROACH", "TABLE_OCCUPIED"):
                self.events.pop()
            else:
                break



class OverlayRenderer:
    """Отрисовка визуализации на кадре."""

    FONT = cv2.FONT_HERSHEY_DUPLEX
    HUD_FONT = cv2.FONT_HERSHEY_SIMPLEX

    @staticmethod
    def draw(
        frame: np.ndarray,
        roi: tuple[int, int, int, int],
        state: TableState,
        detections: list[Detection],
        persons_in_roi: list[Detection],
        fps: float,
        frame_num: int,
        events_count: int,
    ) -> np.ndarray:
        color = STATE_COLORS[state]
        label = STATE_LABELS_RU[state]

        x, y, w, h = roi

        # Полупрозрачная заливка ROI
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

        # Рамка ROI
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)

        # Подпись состояния
        font_scale = 0.8
        text_sz, _ = cv2.getTextSize(label, OverlayRenderer.FONT, font_scale, 2)
        tx, ty = x, max(y - 10, text_sz[1] + 6)
        cv2.rectangle(
            frame,
            (tx - 2, ty - text_sz[1] - 6),
            (tx + text_sz[0] + 6, ty + 6),
            color, -1,
        )
        cv2.putText(frame, label, (tx + 2, ty), OverlayRenderer.FONT, font_scale,
                     (255, 255, 255), 2, cv2.LINE_AA)

        # Bbox всех людей (тонкие)
        for d in detections:
            det_color = (200, 200, 50)
            thickness = 1
            # Если человек в ROI — выделяем ярче
            if d in persons_in_roi:
                det_color = (0, 255, 255)
                thickness = 2
            cv2.rectangle(frame, (d.x1, d.y1), (d.x2, d.y2), det_color, thickness)
            if d.track_id is not None:
                cv2.putText(
                    frame, f"#{d.track_id}",
                    (d.x1, d.y1 - 4),
                    OverlayRenderer.HUD_FONT, 0.45, det_color, 1, cv2.LINE_AA,
                )

        # HUD
        elapsed = frame_num / fps if fps > 0 else 0
        mins, secs = int(elapsed // 60), int(elapsed % 60)
        hud = [
            f"Время: {mins:02d}:{secs:02d}",
            f"Состояние: {label}",
            f"Событий: {events_count}",
            f"Людей в кадре: {len(detections)}",
            f"Людей в зоне: {len(persons_in_roi)}",
        ]
        pad = 10
        for i, line in enumerate(hud):
            hy = 24 + i * 24
            cv2.putText(frame, line, (pad, hy), OverlayRenderer.HUD_FONT, 0.55,
                         (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, line, (pad, hy), OverlayRenderer.HUD_FONT, 0.55,
                         (255, 255, 255), 1, cv2.LINE_AA)

        # Легенда (правый нижний угол)
        fh, fw = frame.shape[:2]
        legend = [
            (STATE_COLORS[TableState.EMPTY], "ПУСТО"),
            (STATE_COLORS[TableState.APPROACH], "ПОДХОД"),
            (STATE_COLORS[TableState.OCCUPIED], "ЗАНЯТО"),
        ]
        for i, (lc, lt) in enumerate(legend):
            ly = fh - 20 - (len(legend) - 1 - i) * 24
            lx = fw - 140
            cv2.rectangle(frame, (lx, ly - 12), (lx + 16, ly + 4), lc, -1)
            cv2.putText(frame, lt, (lx + 22, ly), OverlayRenderer.HUD_FONT, 0.5,
                         (255, 255, 255), 1, cv2.LINE_AA)

        return frame



class ReportGenerator:
    """Формирование аналитики и текстового отчёта."""

    @staticmethod
    def build_dataframe(events: list[TableEvent]) -> pd.DataFrame:
        rows = []
        for e in events:
            rows.append({
                "frame": e.frame_num,
                "timestamp_sec": round(e.timestamp_sec, 2),
                "event": e.event,
                "track_ids": e.track_ids,
                "delay_after_empty_sec": (
                    round(e.delay_after_empty, 2) if e.delay_after_empty is not None else None
                ),
            })
        return pd.DataFrame(rows)

    @staticmethod
    def compute_stats(df: pd.DataFrame) -> dict:
        approach = df[df["event"] == "PERSON_APPROACH"].copy()
        delays = approach["delay_after_empty_sec"].dropna()

        stats: dict = {
            "total_events": len(df),
            "empty_count": int((df["event"] == "TABLE_EMPTY").sum()),
            "occupied_count": int((df["event"] == "TABLE_OCCUPIED").sum()),
            "approach_count": int((df["event"] == "PERSON_APPROACH").sum()),
            "delay_observations": len(delays),
        }

        if len(delays) > 0:
            stats.update({
                "delay_mean": round(float(delays.mean()), 2),
                "delay_median": round(float(delays.median()), 2),
                "delay_std": round(float(delays.std()), 2) if len(delays) > 1 else 0.0,
                "delay_min": round(float(delays.min()), 2),
                "delay_max": round(float(delays.max()), 2),
                "delay_q25": round(float(delays.quantile(0.25)), 2),
                "delay_q75": round(float(delays.quantile(0.75)), 2),
            })

        return stats

    @staticmethod
    def generate_report(
        df: pd.DataFrame,
        stats: dict,
        video_path: str,
        output_path: str,
        roi: tuple[int, int, int, int],
        conf: float,
        report_path: str,
    ) -> str:
        sep = "=" * 64
        lines = [
            sep,
            "  ОТЧЁТ: Система детекции уборки столиков",
            sep,
            f"Видеофайл        : {video_path}",
            f"Выходное видео   : {output_path}",
            f"ROI (x,y,w,h)    : {roi}",
            f"Confidence YOLO  : {conf}",
            "",
            "── Журнал событий ─────────────────────────────────────────────",
            df.to_string(index=False) if not df.empty else "(нет событий)",
            "",
            "── Итоговая статистика ────────────────────────────────────────",
            f"Всего событий               : {stats['total_events']}",
            f"Фиксаций 'стол пустой'      : {stats['empty_count']}",
            f"Фиксаций 'стол занят'       : {stats['occupied_count']}",
            f"Фиксаций 'подход'           : {stats['approach_count']}",
            f"Наблюдений с задержкой       : {stats['delay_observations']}",
        ]

        if "delay_mean" in stats:
            lines += [
                "",
                "── Время между уходом и подходом (сек) ────────────────────────",
                f"  Среднее (mean)   : {stats['delay_mean']:.2f}",
                f"  Медиана (median) : {stats['delay_median']:.2f}",
                f"  Ст. откл. (std)  : {stats['delay_std']:.2f}",
                f"  Минимум          : {stats['delay_min']:.2f}",
                f"  Максимум         : {stats['delay_max']:.2f}",
                f"  Q25              : {stats['delay_q25']:.2f}",
                f"  Q75              : {stats['delay_q75']:.2f}",
            ]
        else:
            lines.append("\n(Недостаточно данных для расчёта задержки)")

        lines.append(sep)
        report_text = "\n".join(lines)

        Path(report_path).write_text(report_text, encoding="utf-8")
        log.info("Отчёт сохранён: %s", report_path)
        return report_text



class VideoProcessor:
    """Оркестратор: читает видео → детекция → трекинг состояния → запись."""

    def __init__(self, args: argparse.Namespace):
        self.video_path = Path(args.video)
        self.output_path = args.output
        self.report_path = args.report
        self.roi_str = args.roi
        self.conf = args.conf
        self.save_frames = args.save_frames

    def run(self) -> None:
        if not self.video_path.exists():
            log.error("Файл не найден: %s", self.video_path)
            sys.exit(1)

        # ── Открытие видео ──
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            log.error("Не удалось открыть видео: %s", self.video_path)
            sys.exit(1)

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        log.info("Видео: %dx%d @ %.1f fps, кадров: %d", frame_w, frame_h, fps, total)

        ret, first_frame = cap.read()
        if not ret:
            log.error("Не удалось прочитать первый кадр.")
            sys.exit(1)

        roi = select_roi(first_frame, self.roi_str)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        # Видеозапись с выбором оптимального кодека
        out = self._create_writer(self.output_path, fps, frame_w, frame_h)
        if out is None or not out.isOpened():
            log.error("Не удалось создать VideoWriter для '%s'.", self.output_path)
            sys.exit(1)

        # Компоненты
        detector = PersonDetector("yolov8n.pt", self.conf)
        tracker = TableStateTracker(roi, fps)
        renderer = OverlayRenderer()

        frame_num = 0
        t_start = time.monotonic()
        problem_frame_saved = False

        log.info("Обработка видео...")

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_num += 1

            # Детекция
            detections = detector.detect(frame)

            # Обновление автомата
            state = tracker.update(frame_num, detections)
            in_roi = tracker.persons_in_roi(detections)

            # Сохранение проблемного кадра (первое перекрытие: много людей рядом с ROI)
            if self.save_frames and not problem_frame_saved:
                if len(detections) >= 3 and state != TableState.EMPTY:
                    cv2.imwrite("problem_frame.jpg", frame)
                    problem_frame_saved = True
                    log.info("Проблемный кадр сохранён: problem_frame.jpg (кадр %d)", frame_num)

            # Визуализация
            frame = renderer.draw(
                frame, roi, state, detections, in_roi,
                fps, frame_num, len(tracker.events),
            )
            out.write(frame)

            # Прогресс
            if frame_num % 500 == 0:
                pct = frame_num / total * 100 if total > 0 else 0
                elapsed = time.monotonic() - t_start
                speed = frame_num / elapsed if elapsed > 0 else 0
                eta = (total - frame_num) / speed if speed > 0 else 0
                log.info(
                    "[%5.1f%%] Кадр %d/%d | %s | %.0f fps | ETA: %.0f сек",
                    pct, frame_num, total,
                    STATE_LABELS_RU.get(state, "?"), speed, eta,
                )

        cap.release()
        out.release()

        elapsed_total = time.monotonic() - t_start
        log.info(
            "Обработка завершена: %d кадров за %.1f сек (%.1f fps)",
            frame_num, elapsed_total, frame_num / elapsed_total if elapsed_total > 0 else 0,
        )

        # Пережатие через ffmpeg (H.264, адекватный размер)
        self._compress_with_ffmpeg(self.output_path, fps)

        # Сохранение пустого кадра
        if self.save_frames:
            cap2 = cv2.VideoCapture(str(self.video_path))
            if cap2.isOpened():
                cap2.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, f = cap2.read()
                if ret:
                    cv2.imwrite("empty_frame.jpg", f)
                    log.info("Кадр пустого стола сохранён: empty_frame.jpg")
                cap2.release()

        # Аналитика
        df = ReportGenerator.build_dataframe(tracker.events)
        stats = ReportGenerator.compute_stats(df)

        log.info("─" * 50)
        if df.empty:
            log.warning("Событий не зафиксировано. Проверьте ROI и --conf.")
            return

        print(df.to_string(index=False))
        print()

        if "delay_mean" in stats:
            log.info(
                "Среднее время ожидания : %.1f сек (%.2f мин)",
                stats["delay_mean"], stats["delay_mean"] / 60,
            )
            log.info(
                "Медиана                : %.1f сек", stats["delay_median"],
            )
            log.info("По %d наблюдениям", stats["delay_observations"])

        report = ReportGenerator.generate_report(
            df, stats,
            video_path=str(self.video_path),
            output_path=self.output_path,
            roi=roi,
            conf=self.conf,
            report_path=self.report_path,
        )
        print("\n" + report)

    @staticmethod
    def _compress_with_ffmpeg(path: str, fps: float) -> None:
        """Пережимает видео через ffmpeg в H.264 для адекватного размера."""
        if not shutil.which("ffmpeg"):
            log.warning("ffmpeg не найден, пережатие пропущено. Видео может быть большим.")
            return

        raw = path + ".raw.mp4"
        try:
            Path(path).rename(raw)
        except OSError as exc:
            log.warning("Не удалось переименовать для пережатия: %s", exc)
            return

        cmd = [
            "ffmpeg", "-y", "-i", raw,
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-r", str(int(fps)),
            "-movflags", "+faststart",
            "-an",  # без аудио
            path,
        ]
        log.info("Пережатие видео через ffmpeg (H.264, CRF=23)...")
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=600,
            )
            if result.returncode == 0:
                raw_sz = Path(raw).stat().st_size / (1024 * 1024)
                new_sz = Path(path).stat().st_size / (1024 * 1024)
                log.info(
                    "Пережатие завершено: %.0f МБ → %.0f МБ (%.1fx сжатие)",
                    raw_sz, new_sz, raw_sz / new_sz if new_sz > 0 else 0,
                )
                Path(raw).unlink()
            else:
                log.warning("ffmpeg ошибка: %s", result.stderr[-500:])
                Path(raw).rename(path)  # откатываем
        except (subprocess.TimeoutExpired, OSError) as exc:
            log.warning("ffmpeg не удалось: %s", exc)
            if Path(raw).exists() and not Path(path).exists():
                Path(raw).rename(path)

    @staticmethod
    def _create_writer(
        path: str, fps: float, w: int, h: int,
    ) -> cv2.VideoWriter:
        """Пробует H.264 (avc1), затем mp4v как fallback."""
        codecs = [
            ("avc1", "H.264"),
            ("mp4v", "MPEG-4"),
        ]
        for tag, name in codecs:
            fourcc = cv2.VideoWriter_fourcc(*tag)
            writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
            if writer.isOpened():
                log.info("Кодек видео: %s (%s)", name, tag)
                return writer
            writer.release()

        # Последний шанс — без кодека
        log.warning("Не удалось подобрать кодек, используем дефолтный.")
        return cv2.VideoWriter(path, 0, fps, (w, h))



def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Детекция уборки столиков по видео",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Примеры:
  python main.py --video "видео 1.mp4"
  python main.py --video "видео 1.mp4" --roi 1080,400,520,380 --conf 0.35
  python main.py --video "видео 1.mp4" --output result.mp4 --no-save-frames""",
    )
    p.add_argument("--video", required=True, help="Путь к входному видеофайлу")
    p.add_argument("--output", default="output.mp4", help="Путь к выходному видео")
    p.add_argument("--report", default="report.txt", help="Путь к текстовому отчёту")
    p.add_argument("--roi", default=None, help="ROI: x,y,w,h")
    p.add_argument("--conf", default=0.40, type=float, help="Confidence порог YOLO (0–1)")
    p.add_argument(
        "--no-save-frames", dest="save_frames", action="store_false",
        help="Не сохранять скриншоты (problem_frame.jpg, empty_frame.jpg)",
    )
    p.set_defaults(save_frames=True)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    processor = VideoProcessor(args)
    processor.run()
