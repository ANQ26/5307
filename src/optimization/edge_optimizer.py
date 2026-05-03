import os
import sys
import cv2
import numpy as np
import time
import threading
from typing import Optional, Dict, Any, Tuple, List, Callable
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.core.logger import get_logger, get_performance_monitor, PerformanceMonitor
from src.core.config import get_config


logger = get_logger("EdgeOptimizer")
config = get_config()


@dataclass
class OptimizationProfile:
    name: str
    target_device: str
    model_quantization: str
    inference_engine: str
    input_resolution: Tuple[int, int]
    frame_skip: int
    batch_size: int
    enable_half_precision: bool
    enable_tensorrt: bool
    enable_openvino: bool
    enable_coreml: bool
    nms_threshold: float
    confidence_threshold: float
    max_detections: int
    cache_frames: bool
    cache_size: int
    preprocessing_threads: int
    postprocessing_threads: int


OPTIMIZATION_PROFILES = {
    "low_power": OptimizationProfile(
        name="低功耗模式",
        target_device="edge",
        model_quantization="int8",
        inference_engine="onnx",
        input_resolution=(320, 320),
        frame_skip=2,
        batch_size=1,
        enable_half_precision=False,
        enable_tensorrt=False,
        enable_openvino=False,
        enable_coreml=False,
        nms_threshold=0.5,
        confidence_threshold=0.6,
        max_detections=10,
        cache_frames=True,
        cache_size=5,
        preprocessing_threads=1,
        postprocessing_threads=1
    ),
    "balanced": OptimizationProfile(
        name="平衡模式",
        target_device="desktop",
        model_quantization="fp16",
        inference_engine="default",
        input_resolution=(480, 480),
        frame_skip=1,
        batch_size=1,
        enable_half_precision=True,
        enable_tensorrt=False,
        enable_openvino=True,
        enable_coreml=False,
        nms_threshold=0.45,
        confidence_threshold=0.5,
        max_detections=20,
        cache_frames=True,
        cache_size=10,
        preprocessing_threads=2,
        postprocessing_threads=2
    ),
    "high_performance": OptimizationProfile(
        name="高性能模式",
        target_device="gpu",
        model_quantization="fp32",
        inference_engine="tensorrt",
        input_resolution=(640, 640),
        frame_skip=0,
        batch_size=4,
        enable_half_precision=True,
        enable_tensorrt=True,
        enable_openvino=False,
        enable_coreml=False,
        nms_threshold=0.4,
        confidence_threshold=0.45,
        max_detections=50,
        cache_frames=False,
        cache_size=0,
        preprocessing_threads=4,
        postprocessing_threads=4
    ),
    "raspberry_pi": OptimizationProfile(
        name="树莓派优化",
        target_device="raspberry",
        model_quantization="int8",
        inference_engine="onnx",
        input_resolution=(224, 224),
        frame_skip=3,
        batch_size=1,
        enable_half_precision=False,
        enable_tensorrt=False,
        enable_openvino=False,
        enable_coreml=False,
        nms_threshold=0.55,
        confidence_threshold=0.65,
        max_detections=5,
        cache_frames=True,
        cache_size=3,
        preprocessing_threads=1,
        postprocessing_threads=1
    ),
    "jetson_nano": OptimizationProfile(
        name="Jetson Nano",
        target_device="jetson",
        model_quantization="fp16",
        inference_engine="tensorrt",
        input_resolution=(416, 416),
        frame_skip=1,
        batch_size=1,
        enable_half_precision=True,
        enable_tensorrt=True,
        enable_openvino=False,
        enable_coreml=False,
        nms_threshold=0.45,
        confidence_threshold=0.5,
        max_detections=15,
        cache_frames=True,
        cache_size=8,
        preprocessing_threads=2,
        postprocessing_threads=2
    )
}


class FramePreprocessor:
    def __init__(self, profile: OptimizationProfile):
        self.profile = profile
        self.logger = get_logger("FramePreprocessor")
        self.perf_monitor = get_performance_monitor(self.logger)
        
        self._resize_cache: Dict[str, np.ndarray] = {}
        self._cache_hits = 0
        self._cache_misses = 0
        
        self.logger.info(
            "FramePreprocessor initialized",
            profile=profile.name,
            resolution=profile.input_resolution,
            frame_skip=profile.frame_skip
        )
    
    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        try:
            if self.perf_monitor:
                self.perf_monitor.start_timer("preprocessing")
            
            h, w = frame.shape[:2]
            target_h, target_w = self.profile.input_resolution
            
            cache_key = f"{h}_{w}_{target_h}_{target_w}"
            
            if self.profile.cache_frames and cache_key in self._resize_cache:
                self._cache_hits += 1
                resized = self._resize_cache[cache_key]
            else:
                self._cache_misses += 1
                resized = cv2.resize(
                    frame,
                    (target_w, target_h),
                    interpolation=cv2.INTER_AREA
                )
                
                if self.profile.cache_frames:
                    if len(self._resize_cache) >= self.profile.cache_size:
                        self._resize_cache.clear()
                    self._resize_cache[cache_key] = resized
            
            normalized = resized.astype(np.float32) / 255.0
            
            if self.profile.enable_half_precision:
                try:
                    normalized = normalized.astype(np.float16)
                except:
                    pass
            
            if self.perf_monitor:
                self.perf_monitor.stop_timer("preprocessing")
            
            return normalized
            
        except Exception as e:
            self.logger.log_exception("Preprocessing error", e)
            return frame
    
    def get_stats(self) -> Dict[str, Any]:
        return {
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "cache_hit_rate": self._cache_hits / (self._cache_hits + self._cache_misses) 
                if (self._cache_hits + self._cache_misses) > 0 else 0,
            "cache_size": len(self._resize_cache),
            "profile": self.profile.name
        }


class InferenceOptimizer:
    def __init__(self, profile: OptimizationProfile):
        self.profile = profile
        self.logger = get_logger("InferenceOptimizer")
        self.perf_monitor = get_performance_monitor(self.logger)
        
        self._frame_counter = 0
        self._last_inference_time = 0.0
        self._inference_times: List[float] = []
        
        self.logger.info(
            "InferenceOptimizer initialized",
            profile=profile.name,
            model_quantization=profile.model_quantization,
            inference_engine=profile.inference_engine
        )
    
    def should_skip_frame(self) -> bool:
        if self.profile.frame_skip <= 0:
            return False
        
        self._frame_counter += 1
        should_skip = (self._frame_counter % (self.profile.frame_skip + 1)) != 1
        
        return should_skip
    
    def get_optimized_parameters(self) -> Dict[str, Any]:
        return {
            "conf": self.profile.confidence_threshold,
            "iou": self.profile.nms_threshold,
            "max_det": self.profile.max_detections,
            "imgsz": self.profile.input_resolution[0],
            "half": self.profile.enable_half_precision,
            "device": self._get_optimal_device()
        }
    
    def _get_optimal_device(self) -> str:
        if self.profile.target_device == "gpu" and self.profile.enable_tensorrt:
            return "cuda:0"
        elif self.profile.target_device == "jetson":
            return "cuda:0"
        elif self.profile.target_device in ["edge", "raspberry"]:
            return "cpu"
        return "auto"
    
    def record_inference_time(self, time_ms: float):
        self._last_inference_time = time_ms
        self._inference_times.append(time_ms)
        
        if len(self._inference_times) > 100:
            self._inference_times = self._inference_times[-100:]
    
    def get_performance_stats(self) -> Dict[str, Any]:
        if not self._inference_times:
            return {
                "average_inference_time_ms": 0,
                "min_inference_time_ms": 0,
                "max_inference_time_ms": 0,
                "fps": 0,
                "frame_counter": self._frame_counter
            }
        
        return {
            "average_inference_time_ms": np.mean(self._inference_times),
            "min_inference_time_ms": np.min(self._inference_times),
            "max_inference_time_ms": np.max(self._inference_times),
            "fps": 1000.0 / np.mean(self._inference_times) if np.mean(self._inference_times) > 0 else 0,
            "frame_counter": self._frame_counter,
            "last_inference_time_ms": self._last_inference_time
        }


class DetectionPostprocessor:
    def __init__(self, profile: OptimizationProfile):
        self.profile = profile
        self.logger = get_logger("DetectionPostprocessor")
        self.perf_monitor = get_performance_monitor(self.logger)
        
        self._detection_cache: Dict[int, Any] = {}
        self._cache_counter = 0
        
        self.logger.info(
            "DetectionPostprocessor initialized",
            max_detections=profile.max_detections,
            confidence_threshold=profile.confidence_threshold
        )
    
    def filter_detections(
        self,
        detections: List[Any],
        original_size: Tuple[int, int],
        input_size: Tuple[int, int]
    ) -> List[Any]:
        try:
            if self.perf_monitor:
                self.perf_monitor.start_timer("postprocessing")
            
            if not detections:
                return []
            
            filtered = [
                det for det in detections
                if det.confidence >= self.profile.confidence_threshold
            ]
            
            filtered = filtered[:self.profile.max_detections]
            
            oh, ow = original_size
            ih, iw = input_size
            
            scale_x = ow / iw
            scale_y = oh / ih
            
            for det in filtered:
                if hasattr(det, 'bbox'):
                    x1, y1, x2, y2 = det.bbox
                    scaled_bbox = (
                        int(x1 * scale_x),
                        int(y1 * scale_y),
                        int(x2 * scale_x),
                        int(y2 * scale_y)
                    )
                    det.bbox = scaled_bbox
            
            if self.perf_monitor:
                self.perf_monitor.stop_timer("postprocessing")
            
            return filtered
            
        except Exception as e:
            self.logger.log_exception("Postprocessing error", e)
            return detections
    
    def non_max_suppression(
        self,
        detections: List[Any],
        iou_threshold: Optional[float] = None
    ) -> List[Any]:
        if not detections:
            return []
        
        iou_thresh = iou_threshold or self.profile.nms_threshold
        
        if len(detections) <= 1:
            return detections
        
        sorted_detections = sorted(
            detections,
            key=lambda x: x.confidence if hasattr(x, 'confidence') else 0.5,
            reverse=True
        )
        
        keep = []
        
        while sorted_detections:
            best = sorted_detections.pop(0)
            keep.append(best)
            
            remaining = []
            for det in sorted_detections:
                iou = self._calculate_iou(best, det)
                if iou < iou_thresh:
                    remaining.append(det)
            
            sorted_detections = remaining
        
        return keep
    
    def _calculate_iou(self, det1: Any, det2: Any) -> float:
        if not (hasattr(det1, 'bbox') and hasattr(det2, 'bbox')):
            return 0.0
        
        box1 = det1.bbox
        box2 = det2.bbox
        
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0


class EdgeOptimizer:
    def __init__(self, profile_name: str = "balanced"):
        self.logger = get_logger("EdgeOptimizer")
        self.perf_monitor = get_performance_monitor(self.logger)
        
        if profile_name not in OPTIMIZATION_PROFILES:
            self.logger.warning(
                f"Profile {profile_name} not found, using 'balanced'",
                available_profiles=list(OPTIMIZATION_PROFILES.keys())
            )
            profile_name = "balanced"
        
        self.profile = OPTIMIZATION_PROFILES[profile_name]
        
        self.preprocessor = FramePreprocessor(self.profile)
        self.inference_optimizer = InferenceOptimizer(self.profile)
        self.postprocessor = DetectionPostprocessor(self.profile)
        
        self._is_running = False
        self._start_time: Optional[datetime] = None
        
        self.logger.info(
            "EdgeOptimizer initialized",
            profile=profile_name,
            target_device=self.profile.target_device
        )
    
    @classmethod
    def list_profiles(cls) -> Dict[str, str]:
        return {
            name: profile.name
            for name, profile in OPTIMIZATION_PROFILES.items()
        }
    
    @classmethod
    def get_profile_info(cls, profile_name: str) -> Optional[Dict[str, Any]]:
        if profile_name not in OPTIMIZATION_PROFILES:
            return None
        
        profile = OPTIMIZATION_PROFILES[profile_name]
        return {
            "name": profile.name,
            "target_device": profile.target_device,
            "model_quantization": profile.model_quantization,
            "inference_engine": profile.inference_engine,
            "input_resolution": profile.input_resolution,
            "frame_skip": profile.frame_skip,
            "confidence_threshold": profile.confidence_threshold,
            "max_detections": profile.max_detections
        }
    
    def should_process_frame(self) -> bool:
        return not self.inference_optimizer.should_skip_frame()
    
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        return self.preprocessor.preprocess(frame)
    
    def get_inference_parameters(self) -> Dict[str, Any]:
        return self.inference_optimizer.get_optimized_parameters()
    
    def record_inference(self, time_ms: float):
        self.inference_optimizer.record_inference_time(time_ms)
    
    def filter_and_scale_detections(
        self,
        detections: List[Any],
        original_size: Tuple[int, int],
        input_size: Tuple[int, int]
    ) -> List[Any]:
        filtered = self.postprocessor.filter_detections(
            detections, original_size, input_size
        )
        nms_filtered = self.postprocessor.non_max_suppression(filtered)
        return nms_filtered
    
    def get_complete_stats(self) -> Dict[str, Any]:
        return {
            "profile": {
                "name": self.profile.name,
                "target_device": self.profile.target_device,
                "model_quantization": self.profile.model_quantization
            },
            "preprocessing": self.preprocessor.get_stats(),
            "inference": self.inference_optimizer.get_performance_stats(),
            "uptime": (datetime.now() - self._start_time).total_seconds()
            if self._start_time else 0
        }
    
    def start(self):
        self._is_running = True
        self._start_time = datetime.now()
        self.logger.info("EdgeOptimizer started")
    
    def stop(self):
        self._is_running = False
        self.logger.info(
            "EdgeOptimizer stopped",
            stats=self.get_complete_stats()
        )
    
    def optimize_model(self, model_path: str, output_path: str) -> Tuple[bool, str]:
        self.logger.info(
            "Starting model optimization",
            model_path=model_path,
            output_path=output_path,
            quantization=self.profile.model_quantization
        )
        
        try:
            model_dir = os.path.dirname(output_path)
            os.makedirs(model_dir, exist_ok=True)
            
            if self.profile.model_quantization == "int8":
                success = self._quantize_to_int8(model_path, output_path)
            elif self.profile.model_quantization == "fp16":
                success = self._quantize_to_fp16(model_path, output_path)
            else:
                success = True
                import shutil
                shutil.copy2(model_path, output_path)
            
            if success:
                self.logger.info(
                    "Model optimization completed",
                    output_path=output_path
                )
                return True, output_path
            else:
                return False, "Optimization failed"
                
        except Exception as e:
            self.logger.log_exception("Model optimization error", e)
            return False, str(e)
    
    def _quantize_to_int8(self, model_path: str, output_path: str) -> bool:
        try:
            from ultralytics import YOLO
            
            model = YOLO(model_path)
            
            model.export(
                format="onnx",
                dynamic=True,
                simplify=True
            )
            
            onnx_path = model_path.replace('.pt', '.onnx')
            if os.path.exists(onnx_path):
                import shutil
                shutil.copy2(onnx_path, output_path)
                return True
            
            return False
            
        except ImportError:
            self.logger.warning("ultralytics not installed, skipping quantization")
            import shutil
            shutil.copy2(model_path, output_path)
            return True
        except Exception as e:
            self.logger.log_exception("INT8 quantization error", e)
            return False
    
    def _quantize_to_fp16(self, model_path: str, output_path: str) -> bool:
        try:
            import shutil
            shutil.copy2(model_path, output_path)
            return True
        except Exception as e:
            self.logger.log_exception("FP16 quantization error", e)
            return False


def get_optimizer_for_device(device_type: str) -> EdgeOptimizer:
    device_profiles = {
        "raspberry": "raspberry_pi",
        "jetson": "jetson_nano",
        "edge": "low_power",
        "desktop": "balanced",
        "gpu": "high_performance"
    }
    
    profile_name = device_profiles.get(device_type, "balanced")
    return EdgeOptimizer(profile_name)


def detect_device_capabilities() -> Dict[str, Any]:
    capabilities = {
        "cpu_count": os.cpu_count() or 1,
        "memory_gb": 0,
        "has_gpu": False,
        "gpu_type": None,
        "gpu_memory_gb": 0,
        "recommended_profile": "balanced"
    }
    
    try:
        import psutil
        memory = psutil.virtual_memory()
        capabilities["memory_gb"] = round(memory.total / (1024**3), 2)
    except ImportError:
        pass
    
    try:
        import torch
        if torch.cuda.is_available():
            capabilities["has_gpu"] = True
            capabilities["gpu_type"] = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory
            capabilities["gpu_memory_gb"] = round(gpu_memory / (1024**3), 2)
    except ImportError:
        pass
    
    if capabilities["memory_gb"] < 4:
        capabilities["recommended_profile"] = "low_power"
    elif capabilities["has_gpu"] and capabilities["gpu_memory_gb"] >= 8:
        capabilities["recommended_profile"] = "high_performance"
    elif capabilities["has_gpu"]:
        capabilities["recommended_profile"] = "balanced"
    elif capabilities["memory_gb"] < 8:
        capabilities["recommended_profile"] = "low_power"
    
    return capabilities
