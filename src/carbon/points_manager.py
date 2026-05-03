import os
import sys
import json
import sqlite3
import threading
import time
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, field
from contextlib import contextmanager
from pathlib import Path
from shutil import copy2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.core.logger import get_logger, get_performance_monitor
from src.core.config import get_config, CarbonPointsConfig, DatabaseConfig


logger = get_logger("CarbonPointsManager")
config = get_config()


@dataclass
class CarbonTransaction:
    id: Optional[int]
    user_id: str
    points: float
    waste_type: str
    item_description: str
    confidence: float
    location: Optional[str]
    timestamp: datetime
    transaction_type: str
    notes: Optional[str] = None
    carbon_reduction_kg: float = 0.0


@dataclass
class UserCarbonProfile:
    user_id: str
    total_points: float = 0.0
    total_items_recycled: int = 0
    level: int = 1
    join_date: datetime = field(default_factory=datetime.now)
    last_activity: Optional[datetime] = None
    streak_days: int = 0
    achievements: List[str] = field(default_factory=list)
    total_carbon_reduction_kg: float = 0.0
    
    def get_level_name(self) -> str:
        levels = {
            1: "环保新手",
            2: "绿色参与者",
            3: "环保达人",
            4: "地球卫士",
            5: "传奇守护者"
        }
        return levels.get(self.level, "环保新手")
    
    def get_next_level_points(self) -> float:
        level_thresholds = {
            1: 100,
            2: 500,
            3: 2000,
            4: 5000,
            5: float('inf')
        }
        return level_thresholds.get(self.level, 100)
    
    def get_progress_to_next_level(self) -> Tuple[float, float]:
        next_level = self.level + 1 if self.level < 5 else self.level
        threshold = self.get_next_level_points()
        current = self.total_points
        
        if self.level >= 5:
            return 100.0, threshold
        
        level_thresholds = {
            1: 0,
            2: 100,
            3: 500,
            4: 2000,
            5: 5000
        }
        current_level_threshold = level_thresholds.get(self.level, 0)
        
        progress = (current - current_level_threshold) / (threshold - current_level_threshold) * 100
        return min(100.0, max(0.0, progress)), threshold


class CarbonPointsManager:
    CARBON_REDUCTION_BY_TYPE = {
        "plastic": 0.05,
        "paper": 0.03,
        "metal": 0.08,
        "glass": 0.04,
        "organic": 0.02,
        "electronic": 0.15,
        "hazardous": 0.01,
        "other": 0.005,
        "redemption": 0.0
    }
    
    def __init__(
        self,
        db_path: Optional[str] = None,
        config_override: Optional[CarbonPointsConfig] = None,
        db_config_override: Optional[DatabaseConfig] = None,
        enable_performance_monitor: bool = True
    ):
        self.logger = get_logger("CarbonPointsManager")
        self.perf_monitor = get_performance_monitor(self.logger) if enable_performance_monitor else None
        
        self.carbon_config = config_override or config.carbon
        self.db_config = db_config_override or config.database
        
        if db_path:
            self.db_path = db_path
        else:
            self.db_path = self.db_config.sqlite_path
        
        self.base_points = self.carbon_config.base_points
        
        self.multipliers = {
            "plastic": self.carbon_config.plastic_multiplier,
            "metal": self.carbon_config.metal_multiplier,
            "glass": self.carbon_config.glass_multiplier,
            "paper": self.carbon_config.paper_multiplier,
            "organic": self.carbon_config.organic_multiplier,
            "electronic": self.carbon_config.electronic_multiplier,
            "hazardous": self.carbon_config.hazardous_multiplier,
            "other": self.carbon_config.other_multiplier
        }
        
        self._lock = threading.Lock()
        self._connection_pool: Dict[int, sqlite3.Connection] = {}
        
        self._transaction_count = 0
        self._user_count = 0
        self._total_points_awarded = 0.0
        
        self._init_database()
        
        self.logger.info(
            "CarbonPointsManager initialized",
            db_path=self.db_path,
            base_points=self.base_points,
            multipliers=self.multipliers
        )
    
    def _get_connection(self) -> sqlite3.Connection:
        thread_id = threading.get_ident()
        
        if thread_id not in self._connection_pool:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA temp_store=MEMORY")
            conn.execute("PRAGMA cache_size=10000")
            
            self._connection_pool[thread_id] = conn
            self.logger.debug(
                "New database connection created",
                thread_id=thread_id,
                pool_size=len(self._connection_pool)
            )
        
        return self._connection_pool[thread_id]
    
    @contextmanager
    def _get_cursor(self, commit: bool = True):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        try:
            yield cursor
            if commit:
                conn.commit()
        except Exception as e:
            conn.rollback()
            self.logger.log_exception("Database operation failed", e)
            raise
        finally:
            cursor.close()
    
    def _init_database(self):
        self.logger.info(
            "Initializing database",
            db_path=self.db_path
        )
        
        db_dir = Path(self.db_path).parent
        db_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            with self._get_cursor() as cursor:
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS user_profiles (
                        user_id TEXT PRIMARY KEY,
                        total_points REAL DEFAULT 0.0,
                        total_items_recycled INTEGER DEFAULT 0,
                        level INTEGER DEFAULT 1,
                        join_date TEXT,
                        last_activity TEXT,
                        streak_days INTEGER DEFAULT 0,
                        achievements TEXT,
                        total_carbon_reduction_kg REAL DEFAULT 0.0
                    )
                ''')
                
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS carbon_transactions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id TEXT,
                        points REAL,
                        waste_type TEXT,
                        item_description TEXT,
                        confidence REAL,
                        location TEXT,
                        timestamp TEXT,
                        transaction_type TEXT,
                        notes TEXT,
                        carbon_reduction_kg REAL DEFAULT 0.0,
                        FOREIGN KEY (user_id) REFERENCES user_profiles(user_id)
                    )
                ''')
                
                cursor.execute('''
                    CREATE INDEX IF NOT EXISTS idx_transactions_user 
                    ON carbon_transactions(user_id)
                ''')
                cursor.execute('''
                    CREATE INDEX IF NOT EXISTS idx_transactions_timestamp 
                    ON carbon_transactions(timestamp)
                ''')
                cursor.execute('''
                    CREATE INDEX IF NOT EXISTS idx_transactions_type 
                    ON carbon_transactions(transaction_type)
                ''')
                
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS system_metrics (
                        metric_name TEXT PRIMARY KEY,
                        metric_value REAL,
                        last_updated TEXT
                    )
                ''')
                
                self.logger.info("Database tables initialized successfully")
                
        except sqlite3.Error as e:
            self.logger.log_exception("Database initialization failed", e)
            raise
    
    def backup_database(self) -> Tuple[bool, str]:
        if not self.db_config.enable_backup:
            self.logger.debug("Database backup is disabled")
            return False, "Backup disabled"
        
        try:
            db_path = Path(self.db_path)
            backup_dir = db_path.parent / "backups"
            backup_dir.mkdir(exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = backup_dir / f"{db_path.stem}_{timestamp}.db"
            
            with self._lock:
                copy2(self.db_path, backup_path)
            
            backup_files = sorted(backup_dir.glob(f"{db_path.stem}_*.db"))
            while len(backup_files) > self.db_config.max_backup_files:
                oldest = backup_files.pop(0)
                oldest.unlink()
            
            self.logger.info(
                "Database backup created",
                backup_path=str(backup_path),
                size_bytes=backup_path.stat().st_size
            )
            
            return True, str(backup_path)
            
        except Exception as e:
            self.logger.log_exception("Database backup failed", e)
            return False, str(e)
    
    def calculate_points(self, waste_type: str, confidence: float = 0.8) -> Tuple[float, float]:
        multiplier = self.multipliers.get(waste_type, self.multipliers["other"])
        base_points_value = self.base_points * multiplier
        
        confidence_bonus = self.carbon_config.calculate_confidence_bonus(confidence)
        total_points = base_points_value + confidence_bonus
        
        carbon_reduction = self.CARBON_REDUCTION_BY_TYPE.get(waste_type, 0.005)
        
        self.logger.debug(
            "Calculated points",
            waste_type=waste_type,
            confidence=confidence,
            base_points=base_points_value,
            confidence_bonus=confidence_bonus,
            total_points=total_points,
            carbon_reduction_kg=carbon_reduction
        )
        
        return total_points, carbon_reduction
    
    def add_points(
        self,
        user_id: str,
        waste_type: str,
        item_description: str,
        confidence: float = 0.8,
        location: Optional[str] = None,
        notes: Optional[str] = None
    ) -> Optional[CarbonTransaction]:
        if not user_id or not user_id.strip():
            self.logger.warning("Invalid user_id")
            return None
        
        if not waste_type or not waste_type.strip():
            self.logger.warning("Invalid waste_type")
            return None
        
        if self.perf_monitor:
            self.perf_monitor.start_timer("add_points")
        
        start_time = time.time()
        
        try:
            points, carbon_reduction = self.calculate_points(waste_type, confidence)
            
            now = datetime.now()
            
            transaction = CarbonTransaction(
                id=None,
                user_id=user_id,
                points=points,
                waste_type=waste_type,
                item_description=item_description,
                confidence=confidence,
                location=location,
                timestamp=now,
                transaction_type="reward",
                notes=notes,
                carbon_reduction_kg=carbon_reduction
            )
            
            with self._lock:
                with self._get_cursor() as cursor:
                    cursor.execute('''
                        INSERT INTO carbon_transactions 
                        (user_id, points, waste_type, item_description, confidence, 
                         location, timestamp, transaction_type, notes, carbon_reduction_kg)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        user_id, points, waste_type, item_description, confidence,
                        location, now.isoformat(), "reward", notes, carbon_reduction
                    ))
                    
                    transaction.id = cursor.lastrowid
                    
                    cursor.execute('''
                        SELECT * FROM user_profiles WHERE user_id = ?
                    ''', (user_id,))
                    
                    row = cursor.fetchone()
                    
                    if row:
                        profile = self._row_to_profile(row)
                        profile.total_points += points
                        profile.total_items_recycled += 1
                        profile.total_carbon_reduction_kg += carbon_reduction
                        profile.last_activity = now
                        
                        profile.streak_days = self._calculate_streak(profile, now)
                        profile.level = self._calculate_level(profile.total_points)
                        
                        new_achievements = self._check_achievements(profile)
                        for achievement in new_achievements:
                            if achievement not in profile.achievements:
                                profile.achievements.append(achievement)
                        
                        cursor.execute('''
                            UPDATE user_profiles 
                            SET total_points = ?, total_items_recycled = ?, level = ?,
                                last_activity = ?, streak_days = ?, achievements = ?,
                                total_carbon_reduction_kg = ?
                            WHERE user_id = ?
                        ''', (
                            profile.total_points, profile.total_items_recycled, profile.level,
                            now.isoformat(), profile.streak_days, 
                            json.dumps(profile.achievements, ensure_ascii=False),
                            profile.total_carbon_reduction_kg,
                            user_id
                        ))
                    else:
                        achievements = []
                        first_achievement = self._check_first_achievement()
                        if first_achievement:
                            achievements.append(first_achievement)
                        
                        cursor.execute('''
                            INSERT INTO user_profiles 
                            (user_id, total_points, total_items_recycled, level, 
                             join_date, last_activity, streak_days, achievements,
                             total_carbon_reduction_kg)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ''', (
                            user_id, points, 1, 1,
                            now.isoformat(), now.isoformat(), 1,
                            json.dumps(achievements, ensure_ascii=False),
                            carbon_reduction
                        ))
                        
                        self._user_count += 1
            
            self._transaction_count += 1
            self._total_points_awarded += points
            
            if self.perf_monitor:
                self.perf_monitor.stop_timer(
                    "add_points",
                    user_id=user_id,
                    points=points,
                    waste_type=waste_type
                )
            
            elapsed_ms = (time.time() - start_time) * 1000
            
            self.logger.info(
                "Points awarded",
                user_id=user_id,
                points=points,
                waste_type=waste_type,
                item=item_description,
                carbon_reduction_kg=carbon_reduction,
                elapsed_ms=elapsed_ms
            )
            
            return transaction
            
        except Exception as e:
            elapsed_ms = (time.time() - start_time) * 1000
            self.logger.log_exception(
                "Failed to add points",
                e,
                user_id=user_id,
                waste_type=waste_type,
                elapsed_ms=elapsed_ms
            )
            return None
    
    def _calculate_streak(self, profile: UserCarbonProfile, now: datetime) -> int:
        if profile.last_activity is None:
            return 1
        
        time_diff = now - profile.last_activity
        
        if time_diff <= timedelta(days=2):
            last_date = profile.last_activity.date()
            current_date = now.date()
            
            if last_date == current_date:
                return profile.streak_days
            elif (current_date - last_date).days == 1:
                return profile.streak_days + 1
            else:
                return 1
        else:
            return 1
    
    def _calculate_level(self, total_points: float) -> int:
        level_thresholds = {
            1: 0,
            2: 100,
            3: 500,
            4: 2000,
            5: 5000
        }
        
        level = 1
        for lvl, threshold in sorted(level_thresholds.items(), reverse=True):
            if total_points >= threshold:
                level = lvl
                break
        
        return level
    
    def _check_first_achievement(self) -> Optional[str]:
        return "第一次回收"
    
    def _check_achievements(self, profile: UserCarbonProfile) -> List[str]:
        achievements = []
        
        if profile.total_items_recycled >= 10 and "10件回收者" not in profile.achievements:
            achievements.append("10件回收者")
        
        if profile.total_items_recycled >= 100 and "环保达人" not in profile.achievements:
            achievements.append("环保达人")
        
        if profile.streak_days >= 7 and "连续7天" not in profile.achievements:
            achievements.append("连续7天")
        
        if profile.streak_days >= 30 and "月度环保者" not in profile.achievements:
            achievements.append("月度环保者")
        
        if profile.total_points >= 500 and "500积分成就" not in profile.achievements:
            achievements.append("500积分成就")
        
        if profile.total_points >= 2000 and "2000积分成就" not in profile.achievements:
            achievements.append("2000积分成就")
        
        if profile.total_carbon_reduction_kg >= 1.0 and "碳减排先锋" not in profile.achievements:
            achievements.append("碳减排先锋")
        
        return achievements
    
    def get_user_profile(self, user_id: str) -> Optional[UserCarbonProfile]:
        if not user_id or not user_id.strip():
            self.logger.warning("Invalid user_id for profile lookup")
            return None
        
        try:
            with self._get_cursor(commit=False) as cursor:
                cursor.execute('SELECT * FROM user_profiles WHERE user_id = ?', (user_id,))
                row = cursor.fetchone()
                
                if row:
                    profile = self._row_to_profile(row)
                    self.logger.debug(
                        "User profile retrieved",
                        user_id=user_id,
                        total_points=profile.total_points,
                        level=profile.level
                    )
                    return profile
                
                self.logger.debug(
                    "User profile not found",
                    user_id=user_id
                )
                return None
                
        except Exception as e:
            self.logger.log_exception(
                "Failed to get user profile",
                e,
                user_id=user_id
            )
            return None
    
    def _row_to_profile(self, row) -> UserCarbonProfile:
        achievements = []
        if row['achievements']:
            try:
                achievements = json.loads(row['achievements'])
            except (json.JSONDecodeError, TypeError):
                self.logger.warning(
                    "Failed to parse achievements JSON",
                    raw_value=str(row['achievements'])
                )
                pass
        
        total_carbon = 0.0
        try:
            total_carbon = float(row['total_carbon_reduction_kg']) if row['total_carbon_reduction_kg'] else 0.0
        except (ValueError, TypeError):
            pass
        
        return UserCarbonProfile(
            user_id=row['user_id'],
            total_points=float(row['total_points']),
            total_items_recycled=int(row['total_items_recycled']),
            level=int(row['level']),
            join_date=datetime.fromisoformat(row['join_date']) if row['join_date'] else datetime.now(),
            last_activity=datetime.fromisoformat(row['last_activity']) if row['last_activity'] else None,
            streak_days=int(row['streak_days']),
            achievements=achievements,
            total_carbon_reduction_kg=total_carbon
        )
    
    def get_transaction_history(
        self,
        user_id: str,
        limit: int = 20,
        days: Optional[int] = None
    ) -> List[CarbonTransaction]:
        if not user_id or not user_id.strip():
            self.logger.warning("Invalid user_id for transaction history")
            return []
        
        try:
            with self._get_cursor(commit=False) as cursor:
                if days:
                    cutoff = (datetime.now() - timedelta(days=days)).isoformat()
                    cursor.execute('''
                        SELECT * FROM carbon_transactions 
                        WHERE user_id = ? AND timestamp >= ?
                        ORDER BY timestamp DESC
                        LIMIT ?
                    ''', (user_id, cutoff, limit))
                else:
                    cursor.execute('''
                        SELECT * FROM carbon_transactions 
                        WHERE user_id = ?
                        ORDER BY timestamp DESC
                        LIMIT ?
                    ''', (user_id, limit))
                
                transactions = []
                for row in cursor.fetchall():
                    try:
                        transactions.append(CarbonTransaction(
                            id=row['id'],
                            user_id=row['user_id'],
                            points=float(row['points']),
                            waste_type=row['waste_type'],
                            item_description=row['item_description'],
                            confidence=float(row['confidence']),
                            location=row['location'],
                            timestamp=datetime.fromisoformat(row['timestamp']),
                            transaction_type=row['transaction_type'],
                            notes=row['notes'],
                            carbon_reduction_kg=float(row['carbon_reduction_kg']) if row['carbon_reduction_kg'] else 0.0
                        ))
                    except Exception as e:
                        self.logger.log_exception("Failed to parse transaction row", e)
                        continue
                
                self.logger.debug(
                    "Transaction history retrieved",
                    user_id=user_id,
                    count=len(transactions)
                )
                
                return transactions
                
        except Exception as e:
            self.logger.log_exception(
                "Failed to get transaction history",
                e,
                user_id=user_id
            )
            return []
    
    def get_statistics(
        self,
        user_id: Optional[str] = None,
        days: int = 30
    ) -> Dict[str, Any]:
        try:
            with self._get_cursor(commit=False) as cursor:
                cutoff = (datetime.now() - timedelta(days=days)).isoformat()
                
                if user_id:
                    cursor.execute('''
                        SELECT 
                            COUNT(*) as total_transactions,
                            SUM(points) as total_points,
                            SUM(carbon_reduction_kg) as total_carbon,
                            COUNT(DISTINCT DATE(timestamp)) as active_days
                        FROM carbon_transactions 
                        WHERE user_id = ? AND timestamp >= ?
                    ''', (user_id, cutoff))
                else:
                    cursor.execute('''
                        SELECT 
                            COUNT(*) as total_transactions,
                            SUM(points) as total_points,
                            SUM(carbon_reduction_kg) as total_carbon,
                            COUNT(DISTINCT user_id) as active_users,
                            COUNT(DISTINCT DATE(timestamp)) as active_days
                        FROM carbon_transactions 
                        WHERE timestamp >= ?
                    ''', (cutoff,))
                
                row = cursor.fetchone()
                
                if user_id:
                    cursor.execute('''
                        SELECT waste_type, COUNT(*) as count, SUM(points) as points, SUM(carbon_reduction_kg) as carbon
                        FROM carbon_transactions 
                        WHERE user_id = ? AND timestamp >= ?
                        GROUP BY waste_type
                        ORDER BY count DESC
                    ''', (user_id, cutoff))
                else:
                    cursor.execute('''
                        SELECT waste_type, COUNT(*) as count, SUM(points) as points, SUM(carbon_reduction_kg) as carbon
                        FROM carbon_transactions 
                        WHERE timestamp >= ?
                        GROUP BY waste_type
                        ORDER BY count DESC
                    ''', (cutoff,))
                
                by_type = {}
                for row_type in cursor.fetchall():
                    by_type[row_type['waste_type']] = {
                        'count': int(row_type['count']),
                        'points': float(row_type['points']) if row_type['points'] else 0.0,
                        'carbon_reduction_kg': float(row_type['carbon']) if row_type['carbon'] else 0.0
                    }
                
                stats = {
                    'period_days': days,
                    'total_transactions': int(row['total_transactions']) if row['total_transactions'] else 0,
                    'total_points': float(row['total_points']) if row['total_points'] else 0.0,
                    'total_carbon_reduction_kg': float(row['total_carbon']) if row['total_carbon'] else 0.0,
                    'by_type': by_type
                }
                
                if user_id:
                    stats['active_days'] = int(row['active_days']) if row['active_days'] else 0
                else:
                    stats['active_users'] = int(row['active_users']) if row['active_users'] else 0
                    stats['active_days'] = int(row['active_days']) if row['active_days'] else 0
                
                self.logger.debug(
                    "Statistics retrieved",
                    user_id=user_id,
                    period_days=days,
                    total_transactions=stats['total_transactions']
                )
                
                return stats
                
        except Exception as e:
            self.logger.log_exception(
                "Failed to get statistics",
                e,
                user_id=user_id
            )
            return {
                'period_days': days,
                'total_transactions': 0,
                'total_points': 0.0,
                'total_carbon_reduction_kg': 0.0,
                'by_type': {},
                'error': str(e)
            }
    
    def redeem_points(
        self,
        user_id: str,
        points: float,
        reason: str,
        location: Optional[str] = None
    ) -> Optional[CarbonTransaction]:
        if not user_id or not user_id.strip():
            self.logger.warning("Invalid user_id for redemption")
            return None
        
        if points <= 0:
            self.logger.warning("Invalid points for redemption", points=points)
            return None
        
        try:
            with self._lock:
                profile = self.get_user_profile(user_id)
                
                if not profile:
                    self.logger.warning("User profile not found for redemption", user_id=user_id)
                    return None
                
                if profile.total_points < points:
                    self.logger.warning(
                        "Insufficient points for redemption",
                        user_id=user_id,
                        requested=points,
                        available=profile.total_points
                    )
                    return None
                
                now = datetime.now()
                
                with self._get_cursor() as cursor:
                    cursor.execute('''
                        INSERT INTO carbon_transactions 
                        (user_id, points, waste_type, item_description, confidence, 
                         location, timestamp, transaction_type, notes, carbon_reduction_kg)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        user_id, -points, "redemption", reason, 1.0,
                        location, now.isoformat(), "redemption", f"兑换: {reason}", 0.0
                    ))
                    
                    transaction_id = cursor.lastrowid
                    
                    cursor.execute('''
                        UPDATE user_profiles 
                        SET total_points = total_points - ?
                        WHERE user_id = ?
                    ''', (points, user_id))
                
                transaction = CarbonTransaction(
                    id=transaction_id,
                    user_id=user_id,
                    points=-points,
                    waste_type="redemption",
                    item_description=reason,
                    confidence=1.0,
                    location=location,
                    timestamp=now,
                    transaction_type="redemption",
                    notes=f"兑换: {reason}",
                    carbon_reduction_kg=0.0
                )
                
                self._transaction_count += 1
                
                self.logger.info(
                    "Points redeemed",
                    user_id=user_id,
                    points=points,
                    reason=reason
                )
                
                return transaction
                
        except Exception as e:
            self.logger.log_exception(
                "Failed to redeem points",
                e,
                user_id=user_id,
                points=points
            )
            return None
    
    def get_leaderboard(
        self,
        limit: int = 10,
        by: str = "total_points"
    ) -> List[Dict[str, Any]]:
        valid_columns = ["total_points", "total_items_recycled", "total_carbon_reduction_kg", "streak_days"]
        if by not in valid_columns:
            self.logger.warning("Invalid leaderboard column", column=by)
            by = "total_points"
        
        try:
            with self._get_cursor(commit=False) as cursor:
                query = f'''
                    SELECT user_id, total_points, total_items_recycled, level, 
                           streak_days, total_carbon_reduction_kg
                    FROM user_profiles 
                    ORDER BY {by} DESC 
                    LIMIT ?
                '''
                cursor.execute(query, (limit,))
                
                leaderboard = []
                for rank, row in enumerate(cursor.fetchall(), 1):
                    leaderboard.append({
                        "rank": rank,
                        "user_id": row['user_id'],
                        "total_points": float(row['total_points']),
                        "total_items_recycled": int(row['total_items_recycled']),
                        "level": int(row['level']),
                        "level_name": self._get_level_name(int(row['level'])),
                        "streak_days": int(row['streak_days']),
                        "total_carbon_reduction_kg": float(row['total_carbon_reduction_kg']) if row['total_carbon_reduction_kg'] else 0.0
                    })
                
                self.logger.debug(
                    "Leaderboard retrieved",
                    count=len(leaderboard),
                    sorted_by=by
                )
                
                return leaderboard
                
        except Exception as e:
            self.logger.log_exception("Failed to get leaderboard", e)
            return []
    
    def _get_level_name(self, level: int) -> str:
        levels = {
            1: "环保新手",
            2: "绿色参与者",
            3: "环保达人",
            4: "地球卫士",
            5: "传奇守护者"
        }
        return levels.get(level, "环保新手")
    
    def get_system_metrics(self) -> Dict[str, Any]:
        try:
            with self._get_cursor(commit=False) as cursor:
                cursor.execute('''
                    SELECT 
                        COUNT(*) as total_users,
                        SUM(total_points) as total_points_system,
                        SUM(total_items_recycled) as total_items_system,
                        SUM(total_carbon_reduction_kg) as total_carbon_system
                    FROM user_profiles
                ''')
                row = cursor.fetchone()
                
                cursor.execute('SELECT COUNT(*) as total_trans FROM carbon_transactions')
                trans_row = cursor.fetchone()
                
                metrics = {
                    "total_users": int(row['total_users']) if row['total_users'] else 0,
                    "total_points_awarded": float(row['total_points_system']) if row['total_points_system'] else 0.0,
                    "total_items_recycled_system": int(row['total_items_system']) if row['total_items_system'] else 0,
                    "total_carbon_reduction_kg_system": float(row['total_carbon_system']) if row['total_carbon_system'] else 0.0,
                    "total_transactions": int(trans_row['total_trans']) if trans_row['total_trans'] else 0,
                    "manager_transaction_count": self._transaction_count,
                    "db_path": self.db_path
                }
                
                trees_equivalent = int(metrics['total_points_awarded'] / 10)
                metrics['trees_equivalent'] = trees_equivalent
                
                self.logger.debug("System metrics retrieved", metrics=metrics)
                
                return metrics
                
        except Exception as e:
            self.logger.log_exception("Failed to get system metrics", e)
            return {
                "error": str(e)
            }
    
    def export_user_data(
        self,
        user_id: str,
        format: str = "json"
    ) -> Optional[str]:
        profile = self.get_user_profile(user_id)
        if not profile:
            self.logger.warning("User not found for export", user_id=user_id)
            return None
        
        transactions = self.get_transaction_history(user_id, limit=1000)
        stats = self.get_statistics(user_id, days=30)
        
        export_data = {
            "export_time": datetime.now().isoformat(),
            "user_profile": {
                "user_id": profile.user_id,
                "total_points": profile.total_points,
                "total_items_recycled": profile.total_items_recycled,
                "level": profile.level,
                "level_name": profile.get_level_name(),
                "join_date": profile.join_date.isoformat() if profile.join_date else None,
                "last_activity": profile.last_activity.isoformat() if profile.last_activity else None,
                "streak_days": profile.streak_days,
                "achievements": profile.achievements,
                "total_carbon_reduction_kg": profile.total_carbon_reduction_kg
            },
            "recent_statistics": stats,
            "transactions": [
                {
                    "id": t.id,
                    "points": t.points,
                    "waste_type": t.waste_type,
                    "item_description": t.item_description,
                    "confidence": t.confidence,
                    "location": t.location,
                    "timestamp": t.timestamp.isoformat(),
                    "transaction_type": t.transaction_type,
                    "notes": t.notes,
                    "carbon_reduction_kg": t.carbon_reduction_kg
                }
                for t in transactions
            ]
        }
        
        if format == "json":
            return json.dumps(export_data, ensure_ascii=False, indent=2, default=str)
        
        self.logger.warning("Unsupported export format", format=format)
        return None
    
    def close(self):
        self.logger.info("Closing CarbonPointsManager connections")
        
        for thread_id, conn in list(self._connection_pool.items()):
            try:
                conn.close()
                self.logger.debug(
                    "Database connection closed",
                    thread_id=thread_id
                )
            except Exception as e:
                self.logger.log_exception(
                    "Error closing database connection",
                    e,
                    thread_id=thread_id
                )
        
        self._connection_pool.clear()
        
        if self.db_config.enable_backup:
            self.backup_database()
        
        self.logger.info("CarbonPointsManager closed")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        if exc_type:
            self.logger.log_exception("Exception during CarbonPointsManager operation", exc_val)
        return False
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        metrics = {
            "transaction_count": self._transaction_count,
            "total_points_awarded": self._total_points_awarded,
            "active_connections": len(self._connection_pool)
        }
        
        if self.perf_monitor:
            metrics["performance_monitor"] = self.perf_monitor.get_metrics_summary()
        
        return metrics
