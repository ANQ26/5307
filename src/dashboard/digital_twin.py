import os
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
import sqlite3
from contextlib import contextmanager


@dataclass
class CommunityStats:
    total_users: int = 0
    active_users_today: int = 0
    total_items_recycled: int = 0
    total_carbon_points: float = 0.0
    carbon_reduction_kg: float = 0.0
    trees_equivalent: int = 0
    water_saved_liters: float = 0.0
    by_waste_type: Dict[str, Dict] = field(default_factory=dict)
    top_users: List[Dict] = field(default_factory=list)


@dataclass
class RealTimeData:
    current_detections: int = 0
    active_trackings: int = 0
    recent_disposals: List[Dict] = field(default_factory=list)
    bin_status: Dict[str, Dict] = field(default_factory=dict)
    community_heatmap: Dict = field(default_factory=dict)


class DigitalTwinDashboard:
    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or "green_footprint.db"
    
    @contextmanager
    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()
    
    def get_community_statistics(
        self,
        days: int = 30
    ) -> CommunityStats:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cutoff = (datetime.now() - timedelta(days=days)).isoformat()
            
            cursor.execute('''
                SELECT COUNT(DISTINCT user_id) as total_users
                FROM user_profiles
            ''')
            total_users = cursor.fetchone()['total_users']
            
            cursor.execute('''
                SELECT COUNT(DISTINCT user_id) as active_users
                FROM carbon_transactions
                WHERE timestamp >= ? AND transaction_type = 'reward'
            ''', (cutoff,))
            active_users = cursor.fetchone()['active_users']
            
            cursor.execute('''
                SELECT 
                    COUNT(*) as total_items,
                    SUM(points) as total_points
                FROM carbon_transactions
                WHERE timestamp >= ? AND transaction_type = 'reward'
            ''', (cutoff,))
            row = cursor.fetchone()
            total_items = row['total_items'] if row['total_items'] else 0
            total_points = row['total_points'] if row['total_points'] else 0.0
            
            cursor.execute('''
                SELECT waste_type, COUNT(*) as count, SUM(points) as points
                FROM carbon_transactions
                WHERE timestamp >= ? AND transaction_type = 'reward'
                GROUP BY waste_type
                ORDER BY count DESC
            ''', (cutoff,))
            
            by_type = {}
            for row in cursor.fetchall():
                by_type[row['waste_type']] = {
                    'count': int(row['count']),
                    'points': float(row['points'])
                }
            
            cursor.execute('''
                SELECT 
                    up.user_id,
                    up.total_points,
                    up.total_items_recycled,
                    up.level,
                    COUNT(ct.id) as recent_transactions
                FROM user_profiles up
                LEFT JOIN carbon_transactions ct ON up.user_id = ct.user_id 
                    AND ct.timestamp >= ? AND ct.transaction_type = 'reward'
                GROUP BY up.user_id
                ORDER BY up.total_points DESC
                LIMIT 10
            ''', (cutoff,))
            
            top_users = []
            for row in cursor.fetchall():
                top_users.append({
                    'user_id': row['user_id'],
                    'total_points': float(row['total_points']),
                    'total_items_recycled': int(row['total_items_recycled']),
                    'level': int(row['level']),
                    'recent_transactions': int(row['recent_transactions'])
                })
        
        carbon_reduction = total_points * 0.1
        trees = int(total_points / 10)
        water_saved = total_points * 0.5
        
        return CommunityStats(
            total_users=total_users,
            active_users_today=active_users,
            total_items_recycled=total_items,
            total_carbon_points=total_points,
            carbon_reduction_kg=carbon_reduction,
            trees_equivalent=trees,
            water_saved_liters=water_saved,
            by_waste_type=by_type,
            top_users=top_users
        )
    
    def get_daily_trend(self, days: int = 7) -> Dict[str, Any]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            data = {}
            for i in range(days):
                date = (datetime.now() - timedelta(days=i)).date()
                date_str = date.isoformat()
                next_date_str = (date + timedelta(days=1)).isoformat()
                
                cursor.execute('''
                    SELECT 
                        COUNT(*) as count,
                        SUM(points) as points,
                        COUNT(DISTINCT user_id) as users
                    FROM carbon_transactions
                    WHERE timestamp >= ? AND timestamp < ?
                        AND transaction_type = 'reward'
                ''', (date_str, next_date_str))
                
                row = cursor.fetchone()
                data[date_str] = {
                    'date': date_str,
                    'items': int(row['count']) if row['count'] else 0,
                    'points': float(row['points']) if row['points'] else 0.0,
                    'users': int(row['users']) if row['users'] else 0
                }
            
            sorted_dates = sorted(data.keys())
            trend = [data[date] for date in sorted_dates]
            
            return {
                'period_days': days,
                'daily_data': trend,
                'total_items': sum(d['items'] for d in trend),
                'total_points': sum(d['points'] for d in trend),
                'average_items_per_day': sum(d['items'] for d in trend) / days if days > 0 else 0
            }
    
    def get_waste_type_distribution(self, days: int = 30) -> Dict[str, Any]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cutoff = (datetime.now() - timedelta(days=days)).isoformat()
            
            cursor.execute('''
                SELECT waste_type, COUNT(*) as count, SUM(points) as points
                FROM carbon_transactions
                WHERE timestamp >= ? AND transaction_type = 'reward'
                GROUP BY waste_type
                ORDER BY count DESC
            ''', (cutoff,))
            
            distribution = []
            total_count = 0
            
            for row in cursor.fetchall():
                count = int(row['count'])
                distribution.append({
                    'type': row['waste_type'],
                    'count': count,
                    'points': float(row['points']),
                    'percentage': 0.0
                })
                total_count += count
            
            if total_count > 0:
                for item in distribution:
                    item['percentage'] = (item['count'] / total_count) * 100
            
            return {
                'period_days': days,
                'distribution': distribution,
                'total_count': total_count
            }
    
    def get_hourly_pattern(self, days: int = 7) -> Dict[str, Any]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cutoff = (datetime.now() - timedelta(days=days)).isoformat()
            
            cursor.execute('''
                SELECT 
                    CAST(strftime('%H', timestamp) as INTEGER) as hour,
                    COUNT(*) as count
                FROM carbon_transactions
                WHERE timestamp >= ? AND transaction_type = 'reward'
                GROUP BY hour
                ORDER BY hour
            ''', (cutoff,))
            
            hourly_data = {h: 0 for h in range(24)}
            for row in cursor.fetchall():
                hour = int(row['hour'])
                hourly_data[hour] = int(row['count'])
            
            pattern = [
                {'hour': hour, 'count': count}
                for hour, count in hourly_data.items()
            ]
            
            peak_hour = max(pattern, key=lambda x: x['count']) if pattern else {'hour': 0, 'count': 0}
            
            return {
                'period_days': days,
                'hourly_pattern': pattern,
                'peak_hour': peak_hour['hour'],
                'peak_count': peak_hour['count']
            }
    
    def generate_dashboard_report(self) -> Dict[str, Any]:
        daily_stats = self.get_community_statistics(days=1)
        weekly_stats = self.get_community_statistics(days=7)
        monthly_stats = self.get_community_statistics(days=30)
        
        daily_trend = self.get_daily_trend(days=7)
        waste_distribution = self.get_waste_type_distribution(days=30)
        hourly_pattern = self.get_hourly_pattern(days=7)
        
        return {
            'generated_at': datetime.now().isoformat(),
            'summary': {
                'total_users': monthly_stats.total_users,
                'active_users_weekly': weekly_stats.active_users_today,
                'total_items_30d': monthly_stats.total_items_recycled,
                'total_points_30d': monthly_stats.total_carbon_points,
                'carbon_reduction_kg': monthly_stats.carbon_reduction_kg,
                'trees_equivalent': monthly_stats.trees_equivalent,
                'water_saved_liters': monthly_stats.water_saved_liters
            },
            'time_periods': {
                'daily': {
                    'items': daily_stats.total_items_recycled,
                    'points': daily_stats.total_carbon_points,
                    'users': daily_stats.active_users_today
                },
                'weekly': {
                    'items': weekly_stats.total_items_recycled,
                    'points': weekly_stats.total_carbon_points,
                    'users': weekly_stats.active_users_today
                },
                'monthly': {
                    'items': monthly_stats.total_items_recycled,
                    'points': monthly_stats.total_carbon_points,
                    'users': monthly_stats.active_users_today
                }
            },
            'daily_trend': daily_trend,
            'waste_distribution': waste_distribution,
            'hourly_pattern': hourly_pattern,
            'top_users': monthly_stats.top_users[:5]
        }
    
    def export_dashboard_data(self, filepath: str, format: str = 'json'):
        report = self.generate_dashboard_report()
        
        if format == 'json':
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
        elif format == 'csv':
            import csv
            
            daily_data = report.get('daily_trend', {}).get('daily_data', [])
            
            with open(filepath, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=['date', 'items', 'points', 'users'])
                writer.writeheader()
                for row in daily_data:
                    writer.writerow({
                        'date': row['date'],
                        'items': row['items'],
                        'points': row['points'],
                        'users': row['users']
                    })
        
        print(f"数据已导出到: {filepath}")
    
    def get_streamlit_dashboard_config(self) -> Dict[str, Any]:
        return {
            'title': "🌱 绿色足迹 - 社区环保数据看板",
            'subtitle': "实时追踪社区减碳贡献",
            'metrics': [
                {
                    'label': "累计碳积分",
                    'key': 'total_points_30d',
                    'icon': '💰',
                    'suffix': '分'
                },
                {
                    'label': "回收物品",
                    'key': 'total_items_30d',
                    'icon': '♻️',
                    'suffix': '件'
                },
                {
                    'label': "碳减排",
                    'key': 'carbon_reduction_kg',
                    'icon': '🌍',
                    'suffix': '公斤'
                },
                {
                    'label': "活跃用户",
                    'key': 'active_users_weekly',
                    'icon': '👥',
                    'suffix': '人'
                }
            ],
            'charts': [
                {
                    'title': "每日回收趋势",
                    'type': 'line',
                    'data_key': 'daily_trend'
                },
                {
                    'title': "垃圾类型分布",
                    'type': 'pie',
                    'data_key': 'waste_distribution'
                },
                {
                    'title': "活跃时段分析",
                    'type': 'bar',
                    'data_key': 'hourly_pattern'
                }
            ]
        }
