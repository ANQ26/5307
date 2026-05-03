import os
import sys
import cv2
import numpy as np
import time
import threading
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.core.logger import get_logger, get_performance_monitor
from src.core.config import get_config, TrackingConfig


logger = get_logger("ObjectTracker")
config = get_config()


@dataclass
class TrackedObject:
    id: int
    class_name: str
    bbox: Tuple[int, int, int, int]
    center: Tuple[int, int]
    confidence: float
    waste_type: str
    start_time: datetime
    trajectory: List[Tuple[int, int]] = field(default_factory=list)
    status: str = "tracking"
    is_disposed: bool = False
    dispose_bin: Optional[str] = None
    carbon_points: float = 0.0
    carbon_reduction_kg: float = 0.0
    tracking_duration_seconds: float = 0.0


@dataclass
class RecyclingZone:
    id: str
    name: str
    zone_type: str
    bbox: Tuple[int, int, int, int]
    capacity: int = 100
    current_count: int = 0
    description: str = ""
    color: Tuple[int, int, int] = (128, 128, 128)


class ObjectTracker:
    ZONE_COLORS = {
        "plastic": (0, 128, 255),
        "paper": (255, 255, 0),
        "metal": (128, 128, 128),
        "glass": (0, 255, 255),
        "organic": (0, 255, 0),
        "electronic": (128, 0, 128),
        "hazardous": (255, 0, 0),
        "other": (0, 0, 0)
    }
    
    def __init__(
        self,
        config_override: Optional[TrackingConfig] = None,
        enable_performance_monitor: bool = True
    ):
        self.logger = get_logger("ObjectTracker")
        self.perf_monitor = get_performance_monitor(self.logger) if enable_performance_monitor else None
        
        self.tracking_config = config_override or config.tracking
        
        self.tracker_type = self.tracking_config.tracker_type
        self.max_frames = int(os.getenv("TRACK_MAX_FRAMES", 100))
        self.min_confidence = self.tracking_config.min_confidence_for_tracking
        self.max_frames_lost = self.tracking_config.max_frames_lost
        
        self.trackers: Dict[int, cv2.Tracker] = {}
        self.tracked_objects: Dict[int, TrackedObject] = {}
        self.next_object_id: int = 1
        self.frame_count: int = 0
        
        self.recycling_zones: Dict[str, RecyclingZone] = {}
        self.disposal_events: List[Dict[str, Any]] = []
        
        self._lock = threading.Lock()
        self._is_running = False
        self._start_time: Optional[datetime] = None
        
        self._total_tracked_objects = 0
        self._total_disposals = 0
        self._correct_disposals = 0
        self._incorrect_disposals = 0
        
        self._init_default_zones()
        
        self.logger.info(
            "ObjectTracker initialized",
            tracker_type=self.tracker_type,
            max_frames_lost=self.max_frames_lost,
            min_confidence=self.min_confidence
        )
    
    def _init_default_zones(self):
        default_zones = [
            ("plastic_bin", "塑料回收桶", "plastic", (50, 50, 150, 250), "用于回收塑料制品"),
            ("paper_bin", "纸张回收桶", "paper", (220, 50, 370, 250), "用于回收纸制品"),
            ("metal_bin", "金属回收桶", "metal", (440, 50, 590, 250), "用于回收金属制品"),
            ("glass_bin", "玻璃回收桶", "glass", (50, 320, 200, 520), "用于回收玻璃制品"),
            ("organic_bin", "厨余垃圾", "organic", (220, 320, 370, 520), "用于回收厨余垃圾"),
            ("other_bin", "其他垃圾", "other", (440, 320, 590, 520), "用于其他垃圾"),
        ]
        
        for zone_id, name, zone_type, bbox, description in default_zones:
            self.add_recycling_zone(
                zone_id=zone_id,
                name=name,
                zone_type=zone_type,
                bbox=bbox,
                description=description
            )
        
        self.logger.info(
            "Default recycling zones initialized",
            zone_count=len(self.recycling_zones)
        )
    
    def add_recycling_zone(
        self,
        zone_id: str,
        name: str,
        zone_type: str,
        bbox: Tuple[int, int, int, int],
        capacity: int = 100,
        description: str = ""
    ) -> bool:
        if not zone_id or not zone_id.strip():
            self.logger.warning("Invalid zone_id")
            return False
        
        if len(bbox) != 4:
            self.logger.warning("Invalid bbox format", bbox=bbox)
            return False
        
        try:
            x1, y1, x2, y2 = bbox
            if x2 <= x1 or y2 <= y1:
                self.logger.warning("Invalid bbox coordinates", bbox=bbox)
                return False
        except Exception as e:
            self.logger.log_exception("Invalid bbox", e)
            return False
        
        color = self.ZONE_COLORS.get(zone_type, (128, 128, 128))
        
        self.recycling_zones[zone_id] = RecyclingZone(
            id=zone_id,
            name=name,
            zone_type=zone_type,
            bbox=bbox,
            capacity=capacity,
            current_count=0,
            description=description,
            color=color
        )
        
        self.logger.debug(
            "Recycling zone added",
            zone_id=zone_id,
            name=name,
            zone_type=zone_type
        )
        
        return True
    
    def remove_recycling_zone(self, zone_id: str) -> bool:
        if zone_id in self.recycling_zones:
            del self.recycling_zones[zone_id]
            self.logger.info("Recycling zone removed", zone_id=zone_id)
            return True
        else:
            self.logger.warning("Recycling zone not found", zone_id=zone_id)
            return False
    
    def _create_tracker(self) -> cv2.Tracker:
        tracker_constructors = {
            "csrt": cv2.legacy.TrackerCSRT_create,
            "kcf": cv2.legacy.TrackerKCF_create,
            "mosse": cv2.legacy.TrackerMOSSE_create,
            "medianflow": cv2.legacy.TrackerMedianFlow_create,
        }
        
        constructor = tracker_constructors.get(self.tracker_type.lower())
        
        if constructor is None:
            self.logger.warning(
                "Unknown tracker type, using CSRT",
                requested=self.tracker_type
            )
            constructor = cv2.legacy.TrackerCSRT_create
        
        try:
            return constructor()
        except Exception as e:
            self.logger.log_exception("Failed to create tracker", e)
            return cv2.legacy.TrackerCSRT_create()
    
    def start_tracking(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        class_name: str,
        confidence: float,
        waste_type: str,
        carbon_points: float = 0.0,
        carbon_reduction_kg: float = 0.0
    ) -> Optional[int]:
        if frame is None or len(frame.shape) < 2:
            self.logger.warning("Invalid frame for tracking")
            return None
        
        if confidence < self.min_confidence:
            self.logger.debug(
                "Confidence below threshold, skipping tracking",
                confidence=confidence,
                threshold=self.min_confidence
            )
            return None
        
        try:
            x1, y1, x2, y2 = bbox
            w = x2 - x1
            h = y2 - y1
            
            if w <= 0 or h <= 0:
                self.logger.warning("Invalid bbox dimensions", bbox=bbox)
                return None
            
            tracker_bbox = (x1, y1, w, h)
            
            tracker = self._create_tracker()
            tracker.init(frame, tracker_bbox)
            
            with self._lock:
                object_id = self.next_object_id
                self.next_object_id += 1
                
                center_x = x1 + w // 2
                center_y = y1 + h // 2
                
                tracked_obj = TrackedObject(
                    id=object_id,
                    class_name=class_name,
                    bbox=bbox,
                    center=(center_x, center_y),
                    confidence=confidence,
                    waste_type=waste_type,
                    start_time=datetime.now(),
                    trajectory=[(center_x, center_y)],
                    carbon_points=carbon_points,
                    carbon_reduction_kg=carbon_reduction_kg
                )
                
                self.trackers[object_id] = tracker
                self.tracked_objects[object_id] = tracked_obj
                self._total_tracked_objects += 1
            
            self.logger.info(
                "Started tracking object",
                object_id=object_id,
                class_name=class_name,
                waste_type=waste_type,
                confidence=confidence
            )
            
            return object_id
            
        except Exception as e:
            self.logger.log_exception(
                "Failed to start tracking",
                e,
                class_name=class_name,
                bbox=bbox
            )
            return None
    
    def start_tracking_multiple(
        self,
        frame: np.ndarray,
        detections: List[Dict[str, Any]]
    ) -> List[int]:
        if frame is None:
            self.logger.warning("Invalid frame for batch tracking")
            return []
        
        started_ids = []
        
        for det in detections:
            try:
                object_id = self.start_tracking(
                    frame=frame,
                    bbox=det.get("bbox", (0, 0, 0, 0)),
                    class_name=det.get("class_name", "unknown"),
                    confidence=det.get("confidence", 0.5),
                    waste_type=det.get("waste_type", "other"),
                    carbon_points=det.get("carbon_points", 0.0),
                    carbon_reduction_kg=det.get("carbon_reduction_kg", 0.0)
                )
                
                if object_id is not None:
                    started_ids.append(object_id)
                    
            except Exception as e:
                self.logger.log_exception("Error starting tracking for detection", e)
                continue
        
        return started_ids
    
    def update(self, frame: np.ndarray) -> List[TrackedObject]:
        if frame is None:
            self.logger.warning("Invalid frame for update")
            return []
        
        if self.perf_monitor:
            self.perf_monitor.start_timer("tracking_update")
        
        start_time = time.time()
        self.frame_count += 1
        
        objects_to_remove = []
        
        with self._lock:
            for object_id, tracker in list(self.trackers.items()):
                try:
                    success, tracker_bbox = tracker.update(frame)
                    
                    if success and object_id in self.tracked_objects:
                        tracked_obj = self.tracked_objects[object_id]
                        
                        x, y, w, h = map(int, tracker_bbox)
                        center_x = x + w // 2
                        center_y = y + h // 2
                        
                        tracked_obj.bbox = (x, y, x + w, y + h)
                        tracked_obj.center = (center_x, center_y)
                        tracked_obj.trajectory.append((center_x, center_y))
                        
                        max_trajectory_length = self.tracking_config.trajectory_buffer_size
                        if len(tracked_obj.trajectory) > max_trajectory_length:
                            tracked_obj.trajectory = tracked_obj.trajectory[-max_trajectory_length:]
                        
                        tracked_obj.tracking_duration_seconds = (
                            datetime.now() - tracked_obj.start_time
                        ).total_seconds()
                        
                        self._check_disposal(tracked_obj)
                    else:
                        objects_to_remove.append(object_id)
                        
                except Exception as e:
                    self.logger.log_exception(
                        "Error updating tracker",
                        e,
                        object_id=object_id
                    )
                    objects_to_remove.append(object_id)
            
            for object_id in objects_to_remove:
                self._stop_tracking(object_id, reason="tracking_failed")
        
        elapsed_ms = (time.time() - start_time) * 1000
        
        if self.perf_monitor:
            self.perf_monitor.stop_timer(
                "tracking_update",
                frame_count=self.frame_count,
                active_objects=len(self.get_active_objects()),
                elapsed_ms=elapsed_ms
            )
        
        self.logger.debug(
            "Tracking update completed",
            frame_count=self.frame_count,
            active_objects=len(self.get_active_objects()),
            elapsed_ms=elapsed_ms
        )
        
        return list(self.tracked_objects.values())
    
    def _check_disposal(self, tracked_obj: TrackedObject):
        if tracked_obj.is_disposed:
            return
        
        for zone_id, zone in self.recycling_zones.items():
            if self._is_in_zone(tracked_obj.center, zone.bbox):
                correct_disposal = (zone.zone_type == tracked_obj.waste_type or 
                                   zone.zone_type == "other" or
                                   tracked_obj.waste_type == "other")
                
                tracked_obj.is_disposed = True
                tracked_obj.dispose_bin = zone_id
                tracked_obj.status = "disposed"
                
                zone.current_count += 1
                
                disposal_event = {
                    "object_id": tracked_obj.id,
                    "class_name": tracked_obj.class_name,
                    "waste_type": tracked_obj.waste_type,
                    "dispose_bin": zone_id,
                    "bin_name": zone.name,
                    "bin_type": zone.zone_type,
                    "carbon_points": tracked_obj.carbon_points,
                    "carbon_reduction_kg": tracked_obj.carbon_reduction_kg,
                    "correct_disposal": correct_disposal,
                    "tracking_duration_seconds": tracked_obj.tracking_duration_seconds,
                    "timestamp": datetime.now().isoformat()
                }
                
                self.disposal_events.append(disposal_event)
                self._total_disposals += 1
                
                if correct_disposal:
                    self._correct_disposals += 1
                else:
                    self._incorrect_disposals += 1
                
                self.logger.info(
                    "Disposal detected",
                    object_id=tracked_obj.id,
                    class_name=tracked_obj.class_name,
                    waste_type=tracked_obj.waste_type,
                    dispose_bin=zone.name,
                    correct=correct_disposal,
                    points=tracked_obj.carbon_points
                )
                
                self._stop_tracking(tracked_obj.id, reason="disposed")
                break
    
    def _is_in_zone(
        self,
        point: Tuple[int, int],
        zone_bbox: Tuple[int, int, int, int]
    ) -> bool:
        try:
            x, y = point
            zx1, zy1, zx2, zy2 = zone_bbox
            
            return zx1 <= x <= zx2 and zy1 <= y <= zy2
            
        except Exception as e:
            self.logger.log_exception("Error checking zone membership", e)
            return False
    
    def _stop_tracking(self, object_id: int, reason: str = "manual"):
        with self._lock:
            if object_id in self.trackers:
                del self.trackers[object_id]
            
            if object_id in self.tracked_objects:
                if not self.tracked_objects[object_id].is_disposed:
                    self.tracked_objects[object_id].status = "lost"
                
                self.logger.debug(
                    "Stopped tracking",
                    object_id=object_id,
                    reason=reason
                )
    
    def stop_all_tracking(self):
        with self._lock:
            self.trackers.clear()
            self.tracked_objects.clear()
        
        self.logger.info("All tracking stopped")
    
    def get_active_objects(self) -> List[TrackedObject]:
        return [
            obj for obj in self.tracked_objects.values()
            if obj.status == "tracking"
        ]
    
    def get_disposed_objects(self) -> List[TrackedObject]:
        return [
            obj for obj in self.tracked_objects.values()
            if obj.is_disposed
        ]
    
    def get_zone_status(self) -> Dict[str, Dict[str, Any]]:
        status = {}
        for zone_id, zone in self.recycling_zones.items():
            fill_percentage = 0.0
            if zone.capacity > 0:
                fill_percentage = (zone.current_count / zone.capacity * 100)
            
            status[zone_id] = {
                "name": zone.name,
                "type": zone.zone_type,
                "current_count": zone.current_count,
                "capacity": zone.capacity,
                "fill_percentage": fill_percentage,
                "description": zone.description,
                "bbox": zone.bbox,
                "color": zone.color
            }
        
        return status
    
    def visualize(
        self,
        frame: np.ndarray,
        show_trajectory: bool = True,
        show_zones: bool = True,
        show_statistics: bool = True
    ) -> np.ndarray:
        if frame is None:
            self.logger.warning("Cannot visualize: frame is None")
            return np.zeros((480, 640, 3), dtype=np.uint8)
        
        output = frame.copy()
        h, w = output.shape[:2]
        
        if show_zones:
            for zone_id, zone in self.recycling_zones.items():
                try:
                    x1, y1, x2, y2 = zone.bbox
                    color = zone.color
                    
                    overlay = output.copy()
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
                    cv2.addWeighted(overlay, 0.2, output, 0.8, 0, output)
                    
                    cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
                    
                    cv2.putText(
                        output,
                        zone.name,
                        (x1 + 10, y1 + 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2
                    )
                    
                    status_text = f"{zone.current_count}/{zone.capacity}"
                    fill_percentage = zone.current_count / zone.capacity if zone.capacity > 0 else 0
                    
                    if fill_percentage > 0.8:
                        status_color = (0, 0, 255)
                    else:
                        status_color = color
                    
                    cv2.putText(
                        output,
                        status_text,
                        (x1 + 10, y2 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        status_color,
                        1
                    )
                    
                except Exception as e:
                    self.logger.log_exception("Error drawing zone", e, zone_id=zone_id)
                    continue
        
        for obj_id, tracked_obj in list(self.tracked_objects.items()):
            try:
                if tracked_obj.status == "tracking":
                    x1, y1, x2, y2 = tracked_obj.bbox
                    
                    color = (0, 255, 0)
                    if tracked_obj.is_disposed:
                        color = (0, 255, 255)
                    
                    cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
                    
                    cv2.circle(output, tracked_obj.center, 4, (255, 0, 0), -1)
                    
                    if show_trajectory and len(tracked_obj.trajectory) > 1:
                        points = np.array(tracked_obj.trajectory, np.int32)
                        cv2.polylines(output, [points], False, (255, 100, 100), 2)
                    
                    label = f"ID:{obj_id} {tracked_obj.class_name}"
                    cv2.putText(
                        output,
                        label,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2
                    )
                    
                    waste_label = f"Type: {tracked_obj.waste_type}"
                    cv2.putText(
                        output,
                        waste_label,
                        (x1, y2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        1
                    )
                    
                    if tracked_obj.carbon_points > 0:
                        points_label = f"+{tracked_obj.carbon_points:.1f} pts"
                        cv2.putText(
                            output,
                            points_label,
                            (x1, y2 + 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 0, 255),
                            1
                        )
                        
            except Exception as e:
                self.logger.log_exception("Error drawing tracked object", e, object_id=obj_id)
                continue
        
        if show_statistics:
            active_count = len(self.get_active_objects())
            disposed_count = len(self.get_disposed_objects())
            
            cv2.putText(
                output,
                f"Frame: {self.frame_count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )
            
            cv2.putText(
                output,
                f"Active: {active_count} | Disposed: {disposed_count}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
            
            if self._total_disposals > 0:
                correct_rate = (self._correct_disposals / self._total_disposals) * 100
                cv2.putText(
                    output,
                    f"Correct Rate: {correct_rate:.1f}%",
                    (10, 85),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0) if correct_rate >= 80 else (0, 165, 255),
                    1
                )
        
        return output
    
    def get_statistics(self) -> Dict[str, Any]:
        active = self.get_active_objects()
        disposed = self.get_disposed_objects()
        
        correct_rate = 0.0
        if self._total_disposals > 0:
            correct_rate = (self._correct_disposals / self._total_disposals) * 100
        
        by_type = {}
        for event in self.disposal_events:
            waste_type = event.get("waste_type", "unknown")
            if waste_type not in by_type:
                by_type[waste_type] = {
                    "count": 0,
                    "total_points": 0.0,
                    "total_carbon_kg": 0.0,
                    "correct_count": 0,
                    "incorrect_count": 0
                }
            
            by_type[waste_type]["count"] += 1
            by_type[waste_type]["total_points"] += event.get("carbon_points", 0)
            by_type[waste_type]["total_carbon_kg"] += event.get("carbon_reduction_kg", 0)
            
            if event.get("correct_disposal"):
                by_type[waste_type]["correct_count"] += 1
            else:
                by_type[waste_type]["incorrect_count"] += 1
        
        stats = {
            "frame_count": self.frame_count,
            "active_objects": len(active),
            "disposed_objects_count": len(disposed),
            "total_tracked_objects": self._total_tracked_objects,
            "total_disposal_events": self._total_disposals,
            "correct_disposals": self._correct_disposals,
            "incorrect_disposals": self._incorrect_disposals,
            "correct_rate_percentage": correct_rate,
            "by_type": by_type,
            "zones": self.get_zone_status(),
            "uptime_seconds": (
                (datetime.now() - self._start_time).total_seconds()
                if self._start_time else 0
            )
        }
        
        return stats
    
    def get_recent_disposals(self, limit: int = 10) -> List[Dict[str, Any]]:
        return self.disposal_events[-limit:]
    
    def save_tracking_data(self, filepath: str) -> Tuple[bool, str]:
        try:
            filepath = Path(filepath)
            filepath.parent.mkdir(parents=True, exist_ok=True)
            
            data = {
                "saved_at": datetime.now().isoformat(),
                "frame_count": self.frame_count,
                "statistics": self.get_statistics(),
                "disposal_events": self.disposal_events,
                "zones": {
                    z_id: {
                        "name": z.name,
                        "zone_type": z.zone_type,
                        "bbox": z.bbox,
                        "capacity": z.capacity,
                        "current_count": z.current_count,
                        "description": z.description
                    }
                    for z_id, z in self.recycling_zones.items()
                }
            }
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2, default=str)
            
            self.logger.info(
                "Tracking data saved",
                filepath=str(filepath),
                event_count=len(self.disposal_events)
            )
            
            return True, str(filepath)
            
        except Exception as e:
            self.logger.log_exception("Failed to save tracking data", e)
            return False, str(e)
    
    def load_tracking_data(self, filepath: str) -> Tuple[bool, Dict[str, Any]]:
        try:
            filepath = Path(filepath)
            if not filepath.exists():
                self.logger.warning("Tracking data file not found", filepath=str(filepath))
                return False, {}
            
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            self.logger.info(
                "Tracking data loaded",
                filepath=str(filepath)
            )
            
            return True, data
            
        except Exception as e:
            self.logger.log_exception("Failed to load tracking data", e)
            return False, {}
    
    def start(self):
        self._is_running = True
        self._start_time = datetime.now()
        self.logger.info("ObjectTracker started")
    
    def stop(self):
        self._is_running = False
        self.stop_all_tracking()
        
        final_stats = self.get_statistics()
        self.logger.info(
            "ObjectTracker stopped",
            statistics=final_stats
        )
    
    def reset_statistics(self):
        self.frame_count = 0
        self._total_tracked_objects = 0
        self._total_disposals = 0
        self._correct_disposals = 0
        self._incorrect_disposals = 0
        self.disposal_events.clear()
        
        for zone in self.recycling_zones.values():
            zone.current_count = 0
        
        self.logger.info("Statistics reset")
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        if exc_type:
            self.logger.log_exception("Exception during tracker operation", exc_val)
        return False
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        metrics = {
            "frame_count": self.frame_count,
            "total_tracked_objects": self._total_tracked_objects,
            "total_disposals": self._total_disposals,
            "correct_rate": (
                self._correct_disposals / self._total_disposals * 100
                if self._total_disposals > 0 else 0.0
            ),
            "active_trackers": len(self.trackers),
            "active_zones": len(self.recycling_zones)
        }
        
        if self.perf_monitor:
            metrics["performance_monitor"] = self.perf_monitor.get_metrics_summary()
        
        return metrics
