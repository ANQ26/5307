import cv2
import numpy as np
import threading
import time
import queue
from typing import Optional, Tuple, Dict, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.core.logger import get_logger, get_performance_monitor
from src.core.config import get_config


@dataclass
class FrameBuffer:
    frame: np.ndarray
    timestamp: datetime
    frame_id: int
    metadata: Dict[str, Any] = field(default_factory=dict)


class ThreadedCamera:
    def __init__(
        self,
        camera_id: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        buffer_size: int = 1,
        max_queue_size: int = 30,
        enable_performance_monitor: bool = True
    ):
        self.logger = get_logger("ThreadedCamera")
        self.perf_monitor = get_performance_monitor(self.logger) if enable_performance_monitor else None
        
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.fps = fps
        self.buffer_size = buffer_size
        self.max_queue_size = max_queue_size
        
        self.cap: Optional[cv2.VideoCapture] = None
        self.running = False
        self.thread: Optional[threading.Thread] = None
        
        self.frame_queue: queue.Queue = queue.Queue(maxsize=max_queue_size)
        self.processed_queue: queue.Queue = queue.Queue(maxsize=max_queue_size)
        
        self.frame_count = 0
        self.dropped_frames = 0
        self.last_frame_time = 0.0
        self.actual_fps = 0.0
        
        self.callbacks: Dict[str, list] = {
            "frame_captured": [],
            "frame_processed": [],
            "error": []
        }
        
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        
        self.logger.info(
            "ThreadedCamera initialized",
            camera_id=camera_id,
            width=width,
            height=height,
            target_fps=fps,
            buffer_size=buffer_size
        )
    
    def add_callback(self, callback_type: str, callback: Callable):
        if callback_type in self.callbacks:
            self.callbacks[callback_type].append(callback)
            self.logger.debug(f"Added callback for {callback_type}")
        else:
            self.logger.warning(f"Unknown callback type: {callback_type}")
    
    def _notify_callbacks(self, callback_type: str, *args, **kwargs):
        if callback_type in self.callbacks:
            for callback in self.callbacks[callback_type]:
                try:
                    callback(*args, **kwargs)
                except Exception as e:
                    self.logger.log_exception(f"Callback error in {callback_type}", e)
    
    def start(self) -> bool:
        if self.running:
            self.logger.warning("Camera already running")
            return True
        
        try:
            self.logger.info(f"Opening camera {self.camera_id}")
            
            self.cap = cv2.VideoCapture(self.camera_id, cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY)
            
            if not self.cap.isOpened():
                self.logger.error(f"Failed to open camera {self.camera_id}")
                return False
            
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, self.buffer_size)
            
            actual_width = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            actual_height = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
            
            self.logger.info(
                "Camera opened successfully",
                actual_width=actual_width,
                actual_height=actual_height,
                actual_fps=actual_fps
            )
            
            self.running = True
            self._stop_event.clear()
            
            self.thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.thread.start()
            
            self.logger.info("Capture thread started")
            return True
            
        except Exception as e:
            self.logger.log_exception("Failed to start camera", e)
            self._notify_callbacks("error", e)
            return False
    
    def _capture_loop(self):
        self.logger.debug("Capture loop started")
        
        frame_times = []
        fps_calculation_interval = 30
        
        while self.running and not self._stop_event.is_set():
            try:
                if self.perf_monitor:
                    self.perf_monitor.start_timer("camera_read")
                
                ret, frame = self.cap.read()
                
                if self.perf_monitor:
                    self.perf_monitor.stop_timer("camera_read")
                
                if not ret:
                    self.logger.warning("Failed to read frame from camera")
                    time.sleep(0.01)
                    continue
                
                current_time = time.time()
                if self.last_frame_time > 0:
                    frame_times.append(current_time - self.last_frame_time)
                    if len(frame_times) >= fps_calculation_interval:
                        self.actual_fps = fps_calculation_interval / sum(frame_times)
                        frame_times = []
                
                self.last_frame_time = current_time
                
                self.frame_count += 1
                
                frame_buffer = FrameBuffer(
                    frame=frame.copy(),
                    timestamp=datetime.now(),
                    frame_id=self.frame_count
                )
                
                try:
                    self.frame_queue.put(frame_buffer, block=False)
                except queue.Full:
                    self.dropped_frames += 1
                    if self.dropped_frames % 10 == 0:
                        self.logger.warning(
                            "Frame queue full, dropping frames",
                            dropped_count=self.dropped_frames
                        )
                
                self._notify_callbacks("frame_captured", frame_buffer)
                
            except Exception as e:
                self.logger.log_exception("Error in capture loop", e)
                self._notify_callbacks("error", e)
                time.sleep(0.1)
        
        self.logger.debug("Capture loop ended")
    
    def read(self, timeout: float = 1.0) -> Tuple[bool, Optional[FrameBuffer]]:
        try:
            frame_buffer = self.frame_queue.get(timeout=timeout)
            return True, frame_buffer
        except queue.Empty:
            return False, None
    
    def read_latest(self) -> Tuple[bool, Optional[FrameBuffer]]:
        latest_frame = None
        while not self.frame_queue.empty():
            try:
                latest_frame = self.frame_queue.get(block=False)
            except queue.Empty:
                break
        
        return latest_frame is not None, latest_frame
    
    def get_actual_fps(self) -> float:
        return self.actual_fps
    
    def get_stats(self) -> Dict[str, Any]:
        return {
            "running": self.running,
            "frame_count": self.frame_count,
            "dropped_frames": self.dropped_frames,
            "actual_fps": self.actual_fps,
            "queue_size": self.frame_queue.qsize(),
            "processed_queue_size": self.processed_queue.qsize()
        }
    
    def stop(self):
        if not self.running:
            return
        
        self.logger.info("Stopping camera...")
        
        self.running = False
        self._stop_event.set()
        
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=5.0)
            if self.thread.is_alive():
                self.logger.warning("Capture thread did not terminate gracefully")
        
        if self.cap:
            self.cap.release()
            self.cap = None
        
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get(block=False)
            except queue.Empty:
                break
        
        self.logger.info(
            "Camera stopped",
            frame_count=self.frame_count,
            dropped_frames=self.dropped_frames,
            actual_fps=self.actual_fps
        )
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        if exc_type:
            self.logger.log_exception("Exception during camera operation", exc_val)
        return False


class FrameProcessor:
    def __init__(
        self,
        camera: ThreadedCamera,
        process_func: Callable[[np.ndarray, Dict], Any],
        num_workers: int = 2,
        max_queue_size: int = 30
    ):
        self.logger = get_logger("FrameProcessor")
        self.perf_monitor = get_performance_monitor(self.logger)
        
        self.camera = camera
        self.process_func = process_func
        self.num_workers = num_workers
        self.max_queue_size = max_queue_size
        
        self.input_queue: queue.Queue = queue.Queue(maxsize=max_queue_size)
        self.output_queue: queue.Queue = queue.Queue(maxsize=max_queue_size)
        
        self.workers: List[threading.Thread] = []
        self.running = False
        self._stop_event = threading.Event()
        
        self.processed_count = 0
        self.skipped_frames = 0
        
        self.callbacks: Dict[str, list] = {
            "processed": [],
            "error": []
        }
        
        self.logger.info(
            "FrameProcessor initialized",
            num_workers=num_workers,
            max_queue_size=max_queue_size
        )
    
    def add_callback(self, callback_type: str, callback: Callable):
        if callback_type in self.callbacks:
            self.callbacks[callback_type].append(callback)
    
    def _notify_callbacks(self, callback_type: str, *args, **kwargs):
        if callback_type in self.callbacks:
            for callback in self.callbacks[callback_type]:
                try:
                    callback(*args, **kwargs)
                except Exception as e:
                    self.logger.log_exception(f"Callback error in {callback_type}", e)
    
    def _worker_loop(self, worker_id: int):
        self.logger.debug(f"Worker {worker_id} started")
        
        while self.running and not self._stop_event.is_set():
            try:
                frame_buffer = self.input_queue.get(timeout=0.5)
                
                if self.perf_monitor:
                    self.perf_monitor.start_timer(f"process_worker_{worker_id}")
                
                try:
                    result = self.process_func(
                        frame_buffer.frame,
                        frame_buffer.metadata
                    )
                    
                    self.processed_count += 1
                    
                    processed_data = {
                        "frame": frame_buffer.frame,
                        "frame_id": frame_buffer.frame_id,
                        "timestamp": frame_buffer.timestamp,
                        "result": result,
                        "metadata": frame_buffer.metadata
                    }
                    
                    try:
                        self.output_queue.put(processed_data, block=False)
                    except queue.Full:
                        self.skipped_frames += 1
                        self.logger.debug("Output queue full, skipping result")
                    
                    self._notify_callbacks("processed", processed_data)
                    
                except Exception as e:
                    self.logger.log_exception(f"Processing error in worker {worker_id}", e)
                    self._notify_callbacks("error", e)
                
                if self.perf_monitor:
                    self.perf_monitor.stop_timer(f"process_worker_{worker_id}")
                
            except queue.Empty:
                continue
            except Exception as e:
                self.logger.log_exception(f"Worker {worker_id} error", e)
        
        self.logger.debug(f"Worker {worker_id} stopped")
    
    def start(self):
        if self.running:
            return
        
        self.logger.info("Starting FrameProcessor workers")
        
        self.running = True
        self._stop_event.clear()
        
        for i in range(self.num_workers):
            worker = threading.Thread(
                target=self._worker_loop,
                args=(i,),
                daemon=True
            )
            worker.start()
            self.workers.append(worker)
        
        self.camera.add_callback("frame_captured", self._on_frame_captured)
        
        self.logger.info(f"Started {self.num_workers} worker threads")
    
    def _on_frame_captured(self, frame_buffer: FrameBuffer):
        try:
            self.input_queue.put(frame_buffer, block=False)
        except queue.Full:
            pass
    
    def get_result(self, timeout: float = 1.0) -> Tuple[bool, Optional[Dict]]:
        try:
            result = self.output_queue.get(timeout=timeout)
            return True, result
        except queue.Empty:
            return False, None
    
    def get_latest_result(self) -> Tuple[bool, Optional[Dict]]:
        latest_result = None
        while not self.output_queue.empty():
            try:
                latest_result = self.output_queue.get(block=False)
            except queue.Empty:
                break
        
        return latest_result is not None, latest_result
    
    def get_stats(self) -> Dict[str, Any]:
        return {
            "running": self.running,
            "processed_count": self.processed_count,
            "skipped_frames": self.skipped_frames,
            "input_queue_size": self.input_queue.qsize(),
            "output_queue_size": self.output_queue.qsize()
        }
    
    def stop(self):
        if not self.running:
            return
        
        self.logger.info("Stopping FrameProcessor...")
        
        self.running = False
        self._stop_event.set()
        
        for i, worker in enumerate(self.workers):
            if worker.is_alive():
                worker.join(timeout=2.0)
                if worker.is_alive():
                    self.logger.warning(f"Worker {i} did not terminate gracefully")
        
        self.workers.clear()
        
        while not self.input_queue.empty():
            try:
                self.input_queue.get(block=False)
            except queue.Empty:
                break
        
        while not self.output_queue.empty():
            try:
                self.output_queue.get(block=False)
            except queue.Empty:
                break
        
        self.logger.info(
            "FrameProcessor stopped",
            processed_count=self.processed_count,
            skipped_frames=self.skipped_frames
        )
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        if exc_type:
            self.logger.log_exception("Exception during processing", exc_val)
        return False


class RealTimePipeline:
    def __init__(
        self,
        camera_id: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        num_workers: int = 2
    ):
        self.logger = get_logger("RealTimePipeline")
        self.perf_monitor = get_performance_monitor(self.logger)
        
        self.camera = ThreadedCamera(
            camera_id=camera_id,
            width=width,
            height=height,
            fps=fps
        )
        
        self.processor: Optional[FrameProcessor] = None
        self.num_workers = num_workers
        
        self.running = False
        self._stop_event = threading.Event()
        
        self.display_thread: Optional[threading.Thread] = None
        self.current_frame: Optional[np.ndarray] = None
        self.current_result: Optional[Dict] = None
        
        self.callbacks: Dict[str, list] = {
            "detection": [],
            "display": [],
            "error": []
        }
        
        self.logger.info("RealTimePipeline initialized")
    
    def add_callback(self, callback_type: str, callback: Callable):
        if callback_type in self.callbacks:
            self.callbacks[callback_type].append(callback)
    
    def _notify_callbacks(self, callback_type: str, *args, **kwargs):
        if callback_type in self.callbacks:
            for callback in self.callbacks[callback_type]:
                try:
                    callback(*args, **kwargs)
                except Exception as e:
                    self.logger.log_exception(f"Callback error in {callback_type}", e)
    
    def set_process_function(self, process_func: Callable[[np.ndarray, Dict], Any]):
        self.processor = FrameProcessor(
            camera=self.camera,
            process_func=process_func,
            num_workers=self.num_workers
        )
        self.processor.add_callback("processed", self._on_processed)
        self.processor.add_callback("error", self._on_error)
        
        self.logger.info("Process function set")
    
    def _on_processed(self, result: Dict):
        self.current_result = result
        self.current_frame = result.get("frame")
        
        self._notify_callbacks("detection", result)
    
    def _on_error(self, error: Exception):
        self._notify_callbacks("error", error)
    
    def _display_loop(self):
        self.logger.debug("Display loop started")
        
        while self.running and not self._stop_event.is_set():
            try:
                if self.current_frame is not None:
                    display_frame = self.current_frame.copy()
                    
                    if self.current_result:
                        result = self.current_result.get("result")
                        if result:
                            self._draw_overlay(display_frame, result)
                    
                    cv2.imshow("Green Footprint - Real Time Detection", display_frame)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        self.logger.info("User requested quit")
                        self.stop()
                        break
                    
                    self._notify_callbacks("display", display_frame)
                
                time.sleep(0.01)
                
            except Exception as e:
                self.logger.log_exception("Display loop error", e)
        
        cv2.destroyAllWindows()
        self.logger.debug("Display loop ended")
    
    def _draw_overlay(self, frame: np.ndarray, result: Dict):
        try:
            h, w = frame.shape[:2]
            
            detections = result.get("detections", [])
            if detections:
                for det in detections:
                    bbox = det.get("bbox")
                    if bbox:
                        x1, y1, x2, y2 = bbox
                        
                        color = (0, 255, 0)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        
                        label = f"{det.get('class_name', 'unknown')} {det.get('confidence', 0):.2f}"
                        cv2.putText(
                            frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
                        )
                        
                        waste_type = det.get("waste_type", "unknown")
                        points = det.get("carbon_points", 0)
                        info_label = f"{waste_type} +{points:.1f}"
                        cv2.putText(
                            frame, info_label, (x1, y2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1
                        )
            
            status_text = f"FPS: {self.camera.get_actual_fps():.1f}"
            cv2.putText(
                frame, status_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2
            )
            
            if self.current_result:
                frame_id = self.current_result.get("frame_id", 0)
                timestamp = self.current_result.get("timestamp")
                cv2.putText(
                    frame, f"Frame: {frame_id}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
                )
            
            help_text = "Press 'q' to quit"
            cv2.putText(
                frame, help_text, (w - 200, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
            )
            
        except Exception as e:
            self.logger.log_exception("Draw overlay error", e)
    
    def start(self, show_display: bool = True):
        if self.running:
            self.logger.warning("Pipeline already running")
            return
        
        if not self.processor:
            self.logger.error("No process function set. Use set_process_function() first.")
            return
        
        self.logger.info("Starting RealTimePipeline...")
        
        self.running = True
        self._stop_event.clear()
        
        if not self.camera.start():
            self.logger.error("Failed to start camera")
            return False
        
        self.processor.start()
        
        if show_display:
            self.display_thread = threading.Thread(target=self._display_loop, daemon=True)
            self.display_thread.start()
            self.logger.info("Display thread started")
        
        self.logger.info("RealTimePipeline started successfully")
        return True
    
    def get_stats(self) -> Dict[str, Any]:
        return {
            "running": self.running,
            "camera": self.camera.get_stats(),
            "processor": self.processor.get_stats() if self.processor else None
        }
    
    def wait(self):
        try:
            while self.running:
                time.sleep(0.1)
        except KeyboardInterrupt:
            self.logger.info("Keyboard interrupt received")
            self.stop()
    
    def stop(self):
        if not self.running:
            return
        
        self.logger.info("Stopping RealTimePipeline...")
        
        self.running = False
        self._stop_event.set()
        
        if self.display_thread and self.display_thread.is_alive():
            self.display_thread.join(timeout=2.0)
        
        if self.processor:
            self.processor.stop()
        
        self.camera.stop()
        
        self.logger.info("RealTimePipeline stopped")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        if exc_type:
            self.logger.log_exception("Exception during pipeline operation", exc_val)
        return False
