import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime
import json
import os
from dotenv import load_dotenv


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


@dataclass
class RecyclingZone:
    id: str
    name: str
    zone_type: str
    bbox: Tuple[int, int, int, int]
    capacity: int = 100
    current_count: int = 0
    description: str = ""


class ObjectTracker:
    def __init__(self):
        load_dotenv()
        
        self.tracker_type = os.getenv("TRACKER_TYPE", "csrt")
        self.max_frames = int(os.getenv("TRACK_MAX_FRAMES", 100))
        
        self.trackers: Dict[int, cv2.Tracker] = {}
        self.tracked_objects: Dict[int, TrackedObject] = {}
        self.next_object_id: int = 1
        self.frame_count: int = 0
        
        self.recycling_zones: Dict[str, RecyclingZone] = {}
        self.disposal_events: List[Dict[str, Any]] = []
        
        self._init_default_zones()
    
    def _init_default_zones(self):
        self.add_recycling_zone(
            zone_id="plastic_bin",
            name="塑料回收桶",
            zone_type="plastic",
            bbox=(50, 50, 200, 300),
            description="用于回收塑料制品"
        )
        
        self.add_recycling_zone(
            zone_id="paper_bin",
            name="纸张回收桶",
            zone_type="paper",
            bbox=(250, 50, 400, 300),
            description="用于回收纸制品"
        )
        
        self.add_recycling_zone(
            zone_id="metal_bin",
            name="金属回收桶",
            zone_type="metal",
            bbox=(450, 50, 600, 300),
            description="用于回收金属制品"
        )
        
        self.add_recycling_zone(
            zone_id="glass_bin",
            name="玻璃回收桶",
            zone_type="glass",
            bbox=(50, 350, 200, 600),
            description="用于回收玻璃制品"
        )
        
        self.add_recycling_zone(
            zone_id="organic_bin",
            name="厨余垃圾",
            zone_type="organic",
            bbox=(250, 350, 400, 600),
            description="用于回收厨余垃圾"
        )
        
        self.add_recycling_zone(
            zone_id="other_bin",
            name="其他垃圾",
            zone_type="other",
            bbox=(450, 350, 600, 600),
            description="用于其他垃圾"
        )
    
    def add_recycling_zone(
        self,
        zone_id: str,
        name: str,
        zone_type: str,
        bbox: Tuple[int, int, int, int],
        capacity: int = 100,
        description: str = ""
    ):
        self.recycling_zones[zone_id] = RecyclingZone(
            id=zone_id,
            name=name,
            zone_type=zone_type,
            bbox=bbox,
            capacity=capacity,
            description=description
        )
    
    def _create_tracker(self) -> cv2.Tracker:
        if self.tracker_type == "csrt":
            return cv2.legacy.TrackerCSRT_create()
        elif self.tracker_type == "kcf":
            return cv2.legacy.TrackerKCF_create()
        elif self.tracker_type == "mosse":
            return cv2.legacy.TrackerMOSSE_create()
        else:
            return cv2.legacy.TrackerCSRT_create()
    
    def start_tracking(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        class_name: str,
        confidence: float,
        waste_type: str,
        carbon_points: float
    ) -> int:
        object_id = self.next_object_id
        self.next_object_id += 1
        
        tracker = self._create_tracker()
        tracker.init(frame, bbox)
        
        x, y, w, h = bbox
        center_x = x + w // 2
        center_y = y + h // 2
        
        tracked_obj = TrackedObject(
            id=object_id,
            class_name=class_name,
            bbox=bbox,
            center=(center_x, center_y),
            confidence=confidence,
            waste_type=waste_type,
            start_time=datetime.now(),
            trajectory=[(center_x, center_y)],
            carbon_points=carbon_points
        )
        
        self.trackers[object_id] = tracker
        self.tracked_objects[object_id] = tracked_obj
        
        return object_id
    
    def update(self, frame: np.ndarray) -> List[TrackedObject]:
        self.frame_count += 1
        
        objects_to_remove = []
        
        for object_id, tracker in self.trackers.items():
            success, bbox = tracker.update(frame)
            
            if success:
                tracked_obj = self.tracked_objects[object_id]
                
                x, y, w, h = map(int, bbox)
                center_x = x + w // 2
                center_y = y + h // 2
                
                tracked_obj.bbox = (x, y, w, h)
                tracked_obj.center = (center_x, center_y)
                tracked_obj.trajectory.append((center_x, center_y))
                
                if len(tracked_obj.trajectory) > 50:
                    tracked_obj.trajectory = tracked_obj.trajectory[-50:]
                
                self._check_disposal(tracked_obj)
            else:
                objects_to_remove.append(object_id)
        
        for object_id in objects_to_remove:
            self._stop_tracking(object_id)
        
        return list(self.tracked_objects.values())
    
    def _check_disposal(self, tracked_obj: TrackedObject):
        if tracked_obj.is_disposed:
            return
        
        for zone_id, zone in self.recycling_zones.items():
            if self._is_in_zone(tracked_obj.center, zone.bbox):
                if zone.zone_type == tracked_obj.waste_type or zone.zone_type == "other":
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
                        "carbon_points": tracked_obj.carbon_points,
                        "correct_disposal": zone.zone_type == tracked_obj.waste_type,
                        "timestamp": datetime.now().isoformat()
                    }
                    self.disposal_events.append(disposal_event)
                    
                    self._stop_tracking(tracked_obj.id)
                    break
    
    def _is_in_zone(
        self,
        point: Tuple[int, int],
        zone_bbox: Tuple[int, int, int, int]
    ) -> bool:
        x, y = point
        zx, zy, zw, zh = zone_bbox
        
        return zx <= x <= zx + zw and zy <= y <= zy + zh
    
    def _stop_tracking(self, object_id: int):
        if object_id in self.trackers:
            del self.trackers[object_id]
        if object_id in self.tracked_objects:
            if not self.tracked_objects[object_id].is_disposed:
                self.tracked_objects[object_id].status = "lost"
    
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
    
    def get_zone_status(self) -> Dict[str, Dict]:
        status = {}
        for zone_id, zone in self.recycling_zones.items():
            status[zone_id] = {
                "name": zone.name,
                "type": zone.zone_type,
                "current_count": zone.current_count,
                "capacity": zone.capacity,
                "fill_percentage": (zone.current_count / zone.capacity * 100) if zone.capacity > 0 else 0,
                "description": zone.description
            }
        return status
    
    def visualize(
        self,
        frame: np.ndarray,
        show_trajectory: bool = True,
        show_zones: bool = True
    ) -> np.ndarray:
        output = frame.copy()
        
        if show_zones:
            zone_colors = {
                "plastic": (0, 128, 255),
                "paper": (255, 255, 0),
                "metal": (128, 128, 128),
                "glass": (0, 255, 255),
                "organic": (0, 255, 0),
                "electronic": (128, 0, 128),
                "hazardous": (255, 0, 0),
                "other": (0, 0, 0)
            }
            
            for zone_id, zone in self.recycling_zones.items():
                x, y, w, h = zone.bbox
                color = zone_colors.get(zone.zone_type, (128, 128, 128))
                
                fill_color = list(color) + [64]
                overlay = output.copy()
                cv2.rectangle(overlay, (x, y), (x + w, y + h), fill_color[:3], -1)
                cv2.addWeighted(overlay, 0.2, output, 0.8, 0, output)
                
                cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
                
                cv2.putText(
                    output,
                    zone.name,
                    (x + 10, y + 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )
                
                status_text = f"{zone.current_count}/{zone.capacity}"
                cv2.putText(
                    output,
                    status_text,
                    (x + 10, y + h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1
                )
        
        for obj_id, tracked_obj in self.tracked_objects.items():
            if tracked_obj.status == "tracking":
                x, y, w, h = tracked_obj.bbox
                
                cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
                
                cv2.circle(output, tracked_obj.center, 4, (255, 0, 0), -1)
                
                if show_trajectory and len(tracked_obj.trajectory) > 1:
                    points = np.array(tracked_obj.trajectory, np.int32)
                    cv2.polylines(output, [points], False, (255, 100, 100), 2)
                
                label = f"ID:{obj_id} {tracked_obj.class_name} {tracked_obj.waste_type}"
                cv2.putText(
                    output,
                    label,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )
        
        cv2.putText(
            output,
            f"Frame: {self.frame_count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )
        
        active_count = len(self.get_active_objects())
        disposed_count = len(self.get_disposed_objects())
        cv2.putText(
            output,
            f"Active: {active_count} | Disposed: {disposed_count}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )
        
        return output
    
    def get_statistics(self) -> Dict[str, Any]:
        disposed = self.get_disposed_objects()
        active = self.get_active_objects()
        
        correct_disposal = 0
        incorrect_disposal = 0
        by_type = {}
        
        for event in self.disposal_events:
            if event.get("correct_disposal"):
                correct_disposal += 1
            else:
                incorrect_disposal += 1
            
            waste_type = event["waste_type"]
            if waste_type not in by_type:
                by_type[waste_type] = {"count": 0, "total_points": 0.0}
            by_type[waste_type]["count"] += 1
            by_type[waste_type]["total_points"] += event.get("carbon_points", 0)
        
        total_correct_rate = 0.0
        total_disposal = correct_disposal + incorrect_disposal
        if total_disposal > 0:
            total_correct_rate = (correct_disposal / total_disposal) * 100
        
        return {
            "frame_count": self.frame_count,
            "active_objects": len(active),
            "disposed_objects": len(disposed),
            "total_disposal_events": len(self.disposal_events),
            "correct_disposal": correct_disposal,
            "incorrect_disposal": incorrect_disposal,
            "correct_rate_percentage": total_correct_rate,
            "by_type": by_type,
            "zones": self.get_zone_status()
        }
    
    def save_tracking_data(self, filepath: str):
        data = {
            "frame_count": self.frame_count,
            "disposal_events": self.disposal_events,
            "zones": {
                z_id: {
                    "name": z.name,
                    "zone_type": z.zone_type,
                    "bbox": z.bbox,
                    "capacity": z.capacity,
                    "current_count": z.current_count
                }
                for z_id, z in self.recycling_zones.items()
            },
            "statistics": self.get_statistics()
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
