import os
import sys
import logging
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler
from datetime import datetime
from typing import Optional, Dict, Any
import json
from dotenv import load_dotenv


load_dotenv()


class StructuredLogger:
    def __init__(self, name: str, log_level: Optional[str] = None):
        self.name = name
        self.log_level = log_level or os.getenv("LOG_LEVEL", "INFO")
        self.logger = self._setup_logger()
    
    def _setup_logger(self) -> logging.Logger:
        logger = logging.getLogger(self.name)
        logger.setLevel(self._get_log_level(self.log_level))
        
        if logger.handlers:
            return logger
        
        log_format = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(log_format)
        console_handler.setLevel(self._get_log_level(self.log_level))
        logger.addHandler(console_handler)
        
        log_dir = os.getenv("LOG_DIR", "logs")
        os.makedirs(log_dir, exist_ok=True)
        
        file_handler = TimedRotatingFileHandler(
            os.path.join(log_dir, f"{self.name}.log"),
            when='midnight',
            interval=1,
            backupCount=30,
            encoding='utf-8'
        )
        file_handler.setFormatter(log_format)
        file_handler.setLevel(self._get_log_level(self.log_level))
        logger.addHandler(file_handler)
        
        error_handler = RotatingFileHandler(
            os.path.join(log_dir, f"{self.name}_error.log"),
            maxBytes=10*1024*1024,
            backupCount=5,
            encoding='utf-8'
        )
        error_handler.setFormatter(log_format)
        error_handler.setLevel(logging.ERROR)
        logger.addHandler(error_handler)
        
        return logger
    
    def _get_log_level(self, level_str: str) -> int:
        levels = {
            'DEBUG': logging.DEBUG,
            'INFO': logging.INFO,
            'WARNING': logging.WARNING,
            'ERROR': logging.ERROR,
            'CRITICAL': logging.CRITICAL
        }
        return levels.get(level_str.upper(), logging.INFO)
    
    def _format_structured(self, message: str, **kwargs) -> str:
        if kwargs:
            structured_data = {
                'message': message,
                **kwargs,
                'timestamp': datetime.now().isoformat()
            }
            return json.dumps(structured_data, ensure_ascii=False, default=str)
        return message
    
    def debug(self, message: str, **kwargs):
        self.logger.debug(self._format_structured(message, **kwargs))
    
    def info(self, message: str, **kwargs):
        self.logger.info(self._format_structured(message, **kwargs))
    
    def warning(self, message: str, **kwargs):
        self.logger.warning(self._format_structured(message, **kwargs))
    
    def error(self, message: str, exc_info: bool = False, **kwargs):
        self.logger.error(
            self._format_structured(message, **kwargs),
            exc_info=exc_info
        )
    
    def critical(self, message: str, exc_info: bool = False, **kwargs):
        self.logger.critical(
            self._format_structured(message, **kwargs),
            exc_info=exc_info
        )
    
    def log_exception(self, message: str, exception: Exception, **kwargs):
        self.logger.error(
            self._format_structured(
                message,
                exception_type=type(exception).__name__,
                exception_message=str(exception),
                **kwargs
            ),
            exc_info=True
        )


class PerformanceMonitor:
    def __init__(self, logger: StructuredLogger):
        self.logger = logger
        self.metrics: Dict[str, Any] = {}
        self.start_times: Dict[str, datetime] = {}
    
    def start_timer(self, operation: str):
        self.start_times[operation] = datetime.now()
    
    def stop_timer(self, operation: str, **kwargs):
        if operation not in self.start_times:
            self.logger.warning(f"Timer for {operation} was not started")
            return
        
        duration = (datetime.now() - self.start_times[operation]).total_seconds() * 1000
        
        if operation not in self.metrics:
            self.metrics[operation] = {
                'count': 0,
                'total_ms': 0,
                'min_ms': float('inf'),
                'max_ms': 0,
                'recent_ms': []
            }
        
        metric = self.metrics[operation]
        metric['count'] += 1
        metric['total_ms'] += duration
        metric['min_ms'] = min(metric['min_ms'], duration)
        metric['max_ms'] = max(metric['max_ms'], duration)
        metric['recent_ms'].append(duration)
        
        if len(metric['recent_ms']) > 100:
            metric['recent_ms'] = metric['recent_ms'][-100:]
        
        avg_ms = metric['total_ms'] / metric['count']
        recent_avg = sum(metric['recent_ms'][-10:]) / min(10, len(metric['recent_ms']))
        
        self.logger.info(
            f"Performance: {operation}",
            duration_ms=duration,
            avg_ms=avg_ms,
            recent_avg_ms=recent_avg,
            min_ms=metric['min_ms'],
            max_ms=metric['max_ms'],
            count=metric['count'],
            **kwargs
        )
        
        del self.start_times[operation]
        return duration
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        summary = {}
        for operation, metric in self.metrics.items():
            avg_ms = metric['total_ms'] / metric['count'] if metric['count'] > 0 else 0
            recent_avg = sum(metric['recent_ms'][-10:]) / min(10, len(metric['recent_ms'])) if metric['recent_ms'] else 0
            
            summary[operation] = {
                'total_count': metric['count'],
                'total_time_ms': metric['total_ms'],
                'avg_ms': avg_ms,
                'recent_avg_ms': recent_avg,
                'min_ms': metric['min_ms'],
                'max_ms': metric['max_ms'],
                'throughput_per_sec': metric['count'] * 1000 / metric['total_ms'] if metric['total_ms'] > 0 else 0
            }
        return summary
    
    def reset_metrics(self):
        self.metrics.clear()
        self.start_times.clear()


def get_logger(name: str = "green_footprint") -> StructuredLogger:
    return StructuredLogger(name)


def get_performance_monitor(logger: Optional[StructuredLogger] = None) -> PerformanceMonitor:
    if logger is None:
        logger = get_logger()
    return PerformanceMonitor(logger)
