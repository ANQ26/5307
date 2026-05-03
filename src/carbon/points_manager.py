import os
import json
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field
from dotenv import load_dotenv
import sqlite3
from contextlib import contextmanager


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


class CarbonPointsManager:
    def __init__(self, db_path: Optional[str] = None):
        load_dotenv()
        
        self.db_path = db_path or os.getenv(
            "DATABASE_URL", 
            "sqlite:///./green_footprint.db"
        ).replace("sqlite:///", "")
        
        self.base_points = float(os.getenv("BASE_CARBON_POINTS", 10))
        
        self.multipliers = {
            "plastic": float(os.getenv("PLASTIC_MULTIPLIER", 1.2)),
            "metal": float(os.getenv("METAL_MULTIPLIER", 1.5)),
            "glass": float(os.getenv("GLASS_MULTIPLIER", 1.3)),
            "paper": float(os.getenv("PAPER_MULTIPLIER", 1.0)),
            "organic": float(os.getenv("ORGANIC_MULTIPLIER", 0.8)),
            "electronic": float(os.getenv("ELECTRONIC_MULTIPLIER", 2.0)),
            "hazardous": float(os.getenv("HAZARDOUS_MULTIPLIER", 0.5)),
            "other": 0.3
        }
        
        self._init_database()
    
    @contextmanager
    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()
    
    def _init_database(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS user_profiles (
                    user_id TEXT PRIMARY KEY,
                    total_points REAL DEFAULT 0.0,
                    total_items_recycled INTEGER DEFAULT 0,
                    level INTEGER DEFAULT 1,
                    join_date TEXT,
                    last_activity TEXT,
                    streak_days INTEGER DEFAULT 0,
                    achievements TEXT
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
            
            conn.commit()
    
    def calculate_points(self, waste_type: str, confidence: float = 0.8) -> float:
        multiplier = self.multipliers.get(waste_type, self.multipliers["other"])
        
        confidence_bonus = 0.0
        if confidence >= 0.9:
            confidence_bonus = 2.0
        elif confidence >= 0.8:
            confidence_bonus = 1.0
        
        return (self.base_points * multiplier) + confidence_bonus
    
    def add_points(
        self,
        user_id: str,
        waste_type: str,
        item_description: str,
        confidence: float = 0.8,
        location: Optional[str] = None,
        notes: Optional[str] = None
    ) -> CarbonTransaction:
        points = self.calculate_points(waste_type, confidence)
        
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
            notes=notes
        )
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO carbon_transactions 
                (user_id, points, waste_type, item_description, confidence, 
                 location, timestamp, transaction_type, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                user_id, points, waste_type, item_description, confidence,
                location, now.isoformat(), "reward", notes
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
                        last_activity = ?, streak_days = ?, achievements = ?
                    WHERE user_id = ?
                ''', (
                    profile.total_points, profile.total_items_recycled, profile.level,
                    now.isoformat(), profile.streak_days, 
                    json.dumps(profile.achievements, ensure_ascii=False),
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
                     join_date, last_activity, streak_days, achievements)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    user_id, points, 1, 1,
                    now.isoformat(), now.isoformat(), 1,
                    json.dumps(achievements, ensure_ascii=False)
                ))
            
            conn.commit()
        
        return transaction
    
    def _calculate_streak(self, profile: UserCarbonProfile, now: datetime) -> int:
        if profile.last_activity is None:
            return 1
        
        time_diff = now - profile.last_activity
        
        if time_diff <= timedelta(days=1):
            if time_diff <= timedelta(hours=24) and time_diff > timedelta(hours=0):
                return profile.streak_days + 1
            else:
                return profile.streak_days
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
        
        return achievements
    
    def get_user_profile(self, user_id: str) -> Optional[UserCarbonProfile]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM user_profiles WHERE user_id = ?', (user_id,))
            row = cursor.fetchone()
            
            if row:
                return self._row_to_profile(row)
            return None
    
    def _row_to_profile(self, row) -> UserCarbonProfile:
        achievements = []
        if row['achievements']:
            try:
                achievements = json.loads(row['achievements'])
            except:
                pass
        
        return UserCarbonProfile(
            user_id=row['user_id'],
            total_points=float(row['total_points']),
            total_items_recycled=int(row['total_items_recycled']),
            level=int(row['level']),
            join_date=datetime.fromisoformat(row['join_date']) if row['join_date'] else datetime.now(),
            last_activity=datetime.fromisoformat(row['last_activity']) if row['last_activity'] else None,
            streak_days=int(row['streak_days']),
            achievements=achievements
        )
    
    def get_transaction_history(
        self,
        user_id: str,
        limit: int = 20,
        days: Optional[int] = None
    ) -> List[CarbonTransaction]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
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
                    notes=row['notes']
                ))
            
            return transactions
    
    def get_statistics(
        self,
        user_id: Optional[str] = None,
        days: int = 30
    ) -> Dict[str, Any]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cutoff = (datetime.now() - timedelta(days=days)).isoformat()
            
            if user_id:
                cursor.execute('''
                    SELECT 
                        COUNT(*) as total_transactions,
                        SUM(points) as total_points,
                        COUNT(DISTINCT DATE(timestamp)) as active_days
                    FROM carbon_transactions 
                    WHERE user_id = ? AND timestamp >= ?
                ''', (user_id, cutoff))
            else:
                cursor.execute('''
                    SELECT 
                        COUNT(*) as total_transactions,
                        SUM(points) as total_points,
                        COUNT(DISTINCT user_id) as active_users,
                        COUNT(DISTINCT DATE(timestamp)) as active_days
                    FROM carbon_transactions 
                    WHERE timestamp >= ?
                ''', (cutoff,))
            
            row = cursor.fetchone()
            
            if user_id:
                cursor.execute('''
                    SELECT waste_type, COUNT(*) as count, SUM(points) as points
                    FROM carbon_transactions 
                    WHERE user_id = ? AND timestamp >= ?
                    GROUP BY waste_type
                    ORDER BY count DESC
                ''', (user_id, cutoff))
            else:
                cursor.execute('''
                    SELECT waste_type, COUNT(*) as count, SUM(points) as points
                    FROM carbon_transactions 
                    WHERE timestamp >= ?
                    GROUP BY waste_type
                    ORDER BY count DESC
                ''', (cutoff,))
            
            by_type = {}
            for row_type in cursor.fetchall():
                by_type[row_type['waste_type']] = {
                    'count': int(row_type['count']),
                    'points': float(row_type['points'])
                }
            
            stats = {
                'period_days': days,
                'total_transactions': int(row['total_transactions']) if row['total_transactions'] else 0,
                'total_points': float(row['total_points']) if row['total_points'] else 0.0,
                'by_type': by_type
            }
            
            if user_id:
                stats['active_days'] = int(row['active_days']) if row['active_days'] else 0
            else:
                stats['active_users'] = int(row['active_users']) if row['active_users'] else 0
                stats['active_days'] = int(row['active_days']) if row['active_days'] else 0
            
            return stats
    
    def redeem_points(
        self,
        user_id: str,
        points: float,
        reason: str,
        location: Optional[str] = None
    ) -> Optional[CarbonTransaction]:
        profile = self.get_user_profile(user_id)
        
        if not profile or profile.total_points < points:
            return None
        
        now = datetime.now()
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO carbon_transactions 
                (user_id, points, waste_type, item_description, confidence, 
                 location, timestamp, transaction_type, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                user_id, -points, "redemption", reason, 1.0,
                location, now.isoformat(), "redemption", f"兑换: {reason}"
            ))
            
            transaction_id = cursor.lastrowid
            
            cursor.execute('''
                UPDATE user_profiles 
                SET total_points = total_points - ?
                WHERE user_id = ?
            ''', (points, user_id))
            
            conn.commit()
        
        return CarbonTransaction(
            id=transaction_id,
            user_id=user_id,
            points=-points,
            waste_type="redemption",
            item_description=reason,
            confidence=1.0,
            location=location,
            timestamp=now,
            transaction_type="redemption",
            notes=f"兑换: {reason}"
        )
