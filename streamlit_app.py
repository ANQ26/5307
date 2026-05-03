#!/usr/bin/env python3
"""
绿色足迹 - 智能垃圾分类与碳积分导视系统
Streamlit Web可视化交互界面
===========================================
这是系统的主界面，提供以下功能：
1. 实时检测 - 摄像头实时识别和分类
2. 图像上传 - 上传图像进行识别
3. 碳积分查询 - 查看用户积分和历史
4. 数据看板 - 社区统计和趋势分析
5. AI助手 - 多模态智能对话
"""

import os
import sys
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
import threading
import queue
import time
from pathlib import Path

import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode, VideoProcessorBase
from streamlit_chat import message

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.core.logger import get_logger, get_performance_monitor
from src.core.config import get_config
from src.vision.yolo_classifier import WasteClassifier, DetectionResult
from src.llm.interaction_manager import LLMInterface, InteractionResponse
from src.carbon.points_manager import CarbonPointsManager, CarbonTransaction, UserCarbonProfile
from src.tracking.object_tracker import ObjectTracker, TrackedObject
from src.dashboard.digital_twin import DigitalTwinDashboard, CommunityStats


logger = get_logger("StreamlitApp")
config = get_config()


st.set_page_config(
    page_title="🌱 绿色足迹 - 智能垃圾分类系统",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2E7D32;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f9e6;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .success-box {
        background-color: #e8f5e9;
        border-left: 4px solid #4caf50;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 4px;
    }
    .info-box {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 4px;
    }
    .warning-box {
        background-color: #fff3e0;
        border-left: 4px solid #ff9800;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 4px;
    }
    .stChatMessage {
        background-color: #f5f5f5;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_classifier() -> WasteClassifier:
    try:
        logger.info("Initializing WasteClassifier")
        return WasteClassifier()
    except Exception as e:
        logger.log_exception("Failed to initialize WasteClassifier", e)
        return None


@st.cache_resource
def get_llm_interface() -> Optional[LLMInterface]:
    try:
        logger.info("Initializing LLMInterface")
        return LLMInterface()
    except Exception as e:
        logger.log_exception("Failed to initialize LLMInterface", e)
        return None


@st.cache_resource
def get_carbon_manager() -> CarbonPointsManager:
    try:
        logger.info("Initializing CarbonPointsManager")
        return CarbonPointsManager()
    except Exception as e:
        logger.log_exception("Failed to initialize CarbonPointsManager", e)
        return None


@st.cache_resource
def get_dashboard() -> DigitalTwinDashboard:
    try:
        logger.info("Initializing DigitalTwinDashboard")
        return DigitalTwinDashboard()
    except Exception as e:
        logger.log_exception("Failed to initialize DigitalTwinDashboard", e)
        return None


def get_current_user_id() -> str:
    if 'current_user_id' not in st.session_state:
        st.session_state.current_user_id = "demo_user_" + datetime.now().strftime("%Y%m%d")
    return st.session_state.current_user_id


def set_current_user_id(user_id: str):
    st.session_state.current_user_id = user_id


def initialize_session_state():
    if 'detection_history' not in st.session_state:
        st.session_state.detection_history = []
    
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    if 'current_user_id' not in st.session_state:
        st.session_state.current_user_id = "demo_user_" + datetime.now().strftime("%Y%m%d")
    
    if 'last_detection_result' not in st.session_state:
        st.session_state.last_detection_result = None


def render_sidebar():
    with st.sidebar:
        st.markdown("## 🌱 绿色足迹")
        st.markdown("---")
        
        page = st.radio(
            "选择功能模块",
            ["🏠 首页", "📷 实时检测", "📤 图像上传", "💰 碳积分", "📊 数据看板", "🤖 AI助手", "⚙️ 设置"],
            key="page_selector"
        )
        
        st.markdown("---")
        
        st.markdown("### 👤 用户设置")
        default_user = get_current_user_id()
        user_id = st.text_input(
            "用户ID",
            value=default_user,
            key="user_id_input"
        )
        
        if st.button("切换用户", type="primary"):
            set_current_user_id(user_id)
            st.success(f"已切换到用户: {user_id}")
        
        st.markdown("---")
        
        st.markdown("### 📈 系统状态")
        classifier = get_classifier()
        if classifier and classifier.model:
            st.success("✅ YOLO模型已加载")
        else:
            st.warning("⚠️ 使用模拟识别模式")
        
        llm = get_llm_interface()
        if llm and llm._get_client():
            st.success("✅ LLM已连接")
        else:
            st.info("ℹ️ LLM使用模拟模式")
        
        st.markdown("---")
        
        st.markdown("### ℹ️ 关于")
        st.info(
            "绿色足迹 v1.0\n\n"
            "智能垃圾分类与碳积分导视系统\n\n"
            "结合YOLOv11、LLM、边缘计算"
        )
        
        return page


def render_home_page():
    st.markdown('<h1 class="main-header">🌱 绿色足迹</h1>', unsafe_allow_html=True)
    st.markdown('<h3 style="text-align: center; color: #555; margin-bottom: 3rem;">智能垃圾分类与碳积分导视系统</h3>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h4>📷 实时检测</h4>
            <p>使用摄像头实时识别垃圾并分类</p>
            <small>支持YOLOv11深度学习模型</small>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h4>💰 碳积分</h4>
            <p>环保行为获得积分奖励</p>
            <small>等级系统、成就解锁</small>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h4>📊 数据看板</h4>
            <p>社区环保数据统计分析</p>
            <small>趋势图表、排行榜</small>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="metric-card">
            <h4>🤖 AI助手</h4>
            <p>多模态智能对话交互</p>
            <small>回收指导、环保知识</small>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.subheader("🚀 快速开始")
        st.markdown("""
        1. **选择用户ID** - 在侧边栏输入您的用户ID
        2. **开始检测** - 点击「实时检测」或上传图片
        3. **获得积分** - 正确分类垃圾自动获得碳积分
        4. **查看统计** - 在「数据看板」查看社区环保数据
        """)
        
        st.markdown('<div class="info-box">', unsafe_allow_html=True)
        st.markdown("**💡 小提示：**")
        st.markdown("- 不同垃圾类型获得不同积分")
        st.markdown("- 电子垃圾获得最高2倍积分")
        st.markdown("- 连续回收可解锁成就")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col_right:
        st.subheader("📋 垃圾类型指南")
        
        waste_types = {
            "♻️ 塑料": "×1.2倍积分 - 瓶子、袋子、容器",
            "📄 纸张": "×1.0倍积分 - 书籍、纸盒、报纸",
            "🔧 金属": "×1.5倍积分 - 罐子、电池、金属制品",
            "🥛 玻璃": "×1.3倍积分 - 瓶子、罐子、玻璃制品",
            "🍎 厨余": "×0.8倍积分 - 食物残渣、果皮",
            "📱 电子": "×2.0倍积分 - 手机、电脑、充电器",
            "⚠️ 有害": "×0.5倍积分 - 电池、化学品、油漆",
            "🗑️ 其他": "×0.3倍积分 - 无法分类的物品"
        }
        
        for icon_type, description in waste_types.items():
            st.markdown(f"- **{icon_type}**: {description}")


def render_real_time_detection():
    st.title("📷 实时检测")
    st.markdown("使用摄像头实时识别和分类垃圾")
    
    classifier = get_classifier()
    carbon_manager = get_carbon_manager()
    user_id = get_current_user_id()
    
    st.markdown(f"**当前用户:** {user_id}")
    
    if 'camera_active' not in st.session_state:
        st.session_state.camera_active = False
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("▶️ 开启摄像头", type="primary", disabled=st.session_state.camera_active):
            st.session_state.camera_active = True
    
    with col2:
        if st.button("⏹️ 关闭摄像头", disabled=not st.session_state.camera_active):
            st.session_state.camera_active = False
    
    with col3:
        if st.button("📸 捕获并积分", disabled=not st.session_state.camera_active):
            st.info("请在摄像头画面中点击捕获按钮")
    
    st.markdown("---")
    
    if st.session_state.camera_active:
        col_cam, col_result = st.columns([1, 1])
        
        with col_cam:
            st.subheader("摄像头画面")
            
            img_file_buffer = st.camera_input(
                "实时画面",
                key="real_time_camera"
            )
            
            if img_file_buffer is not None:
                bytes_data = img_file_buffer.getvalue()
                nparr = np.frombuffer(bytes_data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if frame is not None:
                    detections = classifier.detect_from_image(frame)
                    
                    visualized = classifier.visualize_detection(frame.copy(), detections)
                    
                    st.session_state.last_detection_result = {
                        "frame": visualized,
                        "detections": detections,
                        "timestamp": datetime.now()
                    }
        
        with col_result:
            st.subheader("检测结果")
            
            if st.session_state.last_detection_result:
                result = st.session_state.last_detection_result
                visualized = result["frame"]
                detections = result["detections"]
                
                visualized_rgb = cv2.cvtColor(visualized, cv2.COLOR_BGR2RGB)
                st.image(visualized_rgb, caption="检测结果", use_container_width=True)
                
                if len(detections) > 0:
                    st.success(f"检测到 {len(detections)} 个物体")
                    
                    total_points = 0
                    for i, det in enumerate(detections):
                        with st.expander(f"物体 {i+1}: {det.class_name}"):
                            st.write(f"**垃圾类型:** {det.waste_type}")
                            st.write(f"**置信度:** {det.confidence:.2f}")
                            st.write(f"**碳积分:** +{det.carbon_points:.1f}")
                            st.write(f"**回收指导:** {det.recycling_guide}")
                            
                            total_points += det.carbon_points
                    
                    if st.button("✅ 确认回收并获得积分", type="primary"):
                        with st.spinner("正在记录积分..."):
                            for det in detections:
                                carbon_manager.add_points(
                                    user_id=user_id,
                                    waste_type=det.waste_type,
                                    item_description=det.class_name,
                                    confidence=det.confidence
                                )
                            
                            st.success(f"成功获得 +{total_points:.1f} 碳积分!")
                            
                            st.balloons()
                else:
                    st.warning("未检测到任何物体，请将物品放在摄像头前")
            else:
                st.info("请使用摄像头拍摄物品")
    
    else:
        st.info("点击「开启摄像头」开始实时检测")
        
        st.markdown('<div class="info-box">', unsafe_allow_html=True)
        st.markdown("**📖 使用说明：**")
        st.markdown("1. 点击「开启摄像头」按钮")
        st.markdown("2. 将物品放在摄像头前")
        st.markdown("3. 查看检测结果和积分奖励")
        st.markdown("4. 点击「确认回收」获得积分")
        st.markdown('</div>', unsafe_allow_html=True)


def render_image_upload():
    st.title("📤 图像上传")
    st.markdown("上传图像进行垃圾分类识别")
    
    classifier = get_classifier()
    carbon_manager = get_carbon_manager()
    user_id = get_current_user_id()
    
    st.markdown(f"**当前用户:** {user_id}")
    
    uploaded_file = st.file_uploader(
        "选择图像文件",
        type=['jpg', 'jpeg', 'png', 'bmp'],
        help="支持 JPG、PNG、BMP 格式"
    )
    
    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if image is None:
            st.error("无法读取图像文件")
        else:
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("原始图像")
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                st.image(image_rgb, caption="上传的图像", use_container_width=True)
            
            with st.spinner("正在分析图像..."):
                detections = classifier.detect_from_image(image)
                visualized = classifier.visualize_detection(image.copy(), detections)
            
            with col2:
                st.subheader("检测结果")
                visualized_rgb = cv2.cvtColor(visualized, cv2.COLOR_BGR2RGB)
                st.image(visualized_rgb, caption="检测结果", use_container_width=True)
            
            st.markdown("---")
            
            if len(detections) > 0:
                st.success(f"检测到 {len(detections)} 个物体")
                
                stats = classifier.get_statistics(detections)
                total_points = stats['total_carbon_points']
                
                col_stats1, col_stats2, col_stats3 = st.columns(3)
                with col_stats1:
                    st.metric("检测物体", stats['count'], "个")
                with col_stats2:
                    st.metric("获得积分", f"+{total_points:.1f}", "分")
                with col_stats3:
                    st.metric("垃圾类型", len(stats['by_type']), "种")
                
                st.markdown("### 详细检测结果")
                
                for i, det in enumerate(detections):
                    with st.expander(f"物体 {i+1}: {det.class_name}"):
                        col_det1, col_det2 = st.columns(2)
                        
                        with col_det1:
                            st.write(f"**类别:** {det.class_name}")
                            st.write(f"**垃圾类型:** {det.waste_type}")
                            st.write(f"**置信度:** {det.confidence:.2f}")
                        
                        with col_det2:
                            st.write(f"**碳积分:** +{det.carbon_points:.1f}")
                            st.write(f"**边界框:** {det.bbox}")
                        
                        st.markdown(f"**回收指导:** {det.recycling_guide}")
                
                if st.button("✅ 确认回收并获得积分", type="primary"):
                    with st.spinner("正在记录积分..."):
                        for det in detections:
                            carbon_manager.add_points(
                                user_id=user_id,
                                waste_type=det.waste_type,
                                item_description=det.class_name,
                                confidence=det.confidence
                            )
                        
                        st.success(f"成功获得 +{total_points:.1f} 碳积分!")
                        st.balloons()
                        
                        profile = carbon_manager.get_user_profile(user_id)
                        if profile:
                            st.markdown("### 当前用户状态")
                            col_p1, col_p2, col_p3, col_p4 = st.columns(4)
                            with col_p1:
                                st.metric("总积分", f"{profile.total_points:.1f}")
                            with col_p2:
                                st.metric("总回收", f"{profile.total_items_recycled} 件")
                            with col_p3:
                                st.metric("等级", f"{profile.get_level_name()}")
                            with col_p4:
                                st.metric("连续天数", f"{profile.streak_days} 天")
            else:
                st.warning("未检测到任何物体，请尝试上传更清晰的图像")
    else:
        st.info("请上传图像文件进行识别")
        
        st.markdown('<div class="info-box">', unsafe_allow_html=True)
        st.markdown("**📖 上传建议：**")
        st.markdown("- 确保物品在图像中心")
        st.markdown("- 光线充足，避免反光")
        st.markdown("- 物品清晰可见，无遮挡")
        st.markdown("- 支持 JPG、PNG、BMP 格式")
        st.markdown('</div>', unsafe_allow_html=True)


def render_carbon_points():
    st.title("💰 碳积分系统")
    st.markdown("查看您的碳积分、等级和历史记录")
    
    carbon_manager = get_carbon_manager()
    user_id = get_current_user_id()
    
    st.markdown(f"**当前用户:** {user_id}")
    
    profile = carbon_manager.get_user_profile(user_id)
    
    if profile:
        st.markdown("---")
        st.subheader("📊 当前状态")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "总积分",
                f"{profile.total_points:.1f}",
                delta=f"Lv.{profile.level}",
                delta_color="normal"
            )
        
        with col2:
            st.metric(
                "等级",
                profile.get_level_name(),
                delta=f"需要 {profile.get_next_level_points()} 分升级"
            )
        
        with col3:
            st.metric(
                "回收物品",
                f"{profile.total_items_recycled}",
                "件"
            )
        
        with col4:
            st.metric(
                "连续天数",
                f"{profile.streak_days}",
                "天"
            )
        
        if profile.achievements:
            st.markdown("### 🏆 成就")
            achievement_cols = st.columns(len(profile.achievements))
            for i, achievement in enumerate(profile.achievements):
                with achievement_cols[i]:
                    st.markdown(f"**✨ {achievement}**")
        
        st.markdown("---")
        st.subheader("📈 积分进度")
        
        next_level_points = profile.get_next_level_points()
        current_points = profile.total_points
        progress = min(current_points / next_level_points * 100, 100)
        
        st.progress(progress / 100)
        st.write(f"进度: {current_points:.1f} / {next_level_points:.1f} 分 ({progress:.1f}%)")
        
        if progress >= 100:
            st.success("🎉 恭喜！您已达到最高等级！")
        else:
            remaining = next_level_points - current_points
            st.info(f"还需要 {remaining:.1f} 分即可升级到下一等级")
        
        st.markdown("---")
        st.subheader("📋 交易历史")
        
        history = carbon_manager.get_transaction_history(user_id, limit=20)
        
        if history:
            history_data = []
            for trans in history:
                history_data.append({
                    "时间": trans.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    "物品": trans.item_description,
                    "类型": trans.waste_type,
                    "积分": trans.points,
                    "置信度": trans.confidence
                })
            
            df = pd.DataFrame(history_data)
            
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )
            
            st.markdown("### 📊 统计分析")
            
            stats = carbon_manager.get_statistics(user_id=user_id, days=30)
            
            col_s1, col_s2, col_s3 = st.columns(3)
            
            with col_s1:
                st.metric("30天交易次数", stats['total_transactions'])
            with col_s2:
                st.metric("30天获得积分", f"{stats['total_points']:.1f}")
            with col_s3:
                st.metric("活跃天数", stats['active_days'])
            
            if stats['by_type']:
                st.markdown("#### 按类型分布")
                
                type_data = []
                for waste_type, data in stats['by_type'].items():
                    type_data.append({
                        "类型": waste_type,
                        "数量": data['count'],
                        "积分": data['points']
                    })
                
                type_df = pd.DataFrame(type_data)
                
                col_chart1, col_chart2 = st.columns(2)
                
                with col_chart1:
                    fig = px.pie(
                        type_df,
                        values='数量',
                        names='类型',
                        title='回收数量分布'
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                with col_chart2:
                    fig = px.bar(
                        type_df,
                        x='类型',
                        y='积分',
                        title='积分获得分布',
                        color='类型'
                    )
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("暂无交易记录")
        
        st.markdown("---")
        st.subheader("💡 积分说明")
        
        st.markdown("""
        | 垃圾类型 | 积分倍数 | 说明 |
        |---------|---------|------|
        | 电子垃圾 | ×2.0 | 最高奖励 |
        | 金属 | ×1.5 | 高价值回收 |
        | 玻璃 | ×1.3 | 可循环利用 |
        | 塑料 | ×1.2 | 常见回收 |
        | 纸张 | ×1.0 | 基础奖励 |
        | 厨余 | ×0.8 | 有机处理 |
        | 有害 | ×0.5 | 特殊处理 |
        | 其他 | ×0.3 | 最低奖励 |
        """)
        
        st.markdown('<div class="info-box">', unsafe_allow_html=True)
        st.markdown("**额外奖励：**")
        st.markdown("- 高置信度(≥90%)额外 +2分")
        st.markdown("- 中置信度(≥80%)额外 +1分")
        st.markdown("- 连续回收可解锁成就")
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("该用户暂无记录，请先进行垃圾分类回收")
        
        st.markdown('<div class="warning-box">', unsafe_allow_html=True)
        st.markdown("**提示：**")
        st.markdown("1. 前往「实时检测」或「图像上传」页面")
        st.markdown("2. 进行垃圾分类识别")
        st.markdown("3. 确认回收后自动获得积分")
        st.markdown('</div>', unsafe_allow_html=True)


def render_dashboard():
    st.title("📊 数据看板")
    st.markdown("社区环保数据统计与分析")
    
    dashboard = get_dashboard()
    carbon_manager = get_carbon_manager()
    
    report = dashboard.generate_dashboard_report()
    
    st.markdown(f"**报告生成时间:** {report['generated_at']}")
    st.markdown("---")
    
    summary = report['summary']
    
    st.subheader("🌍 社区总体数据")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "总用户数",
            summary['total_users'],
            "人"
        )
    
    with col2:
        st.metric(
            "本周活跃用户",
            summary['active_users_weekly'],
            "人"
        )
    
    with col3:
        st.metric(
            "30天回收物品",
            summary['total_items_30d'],
            "件"
        )
    
    with col4:
        st.metric(
            "30天碳积分",
            f"{summary['total_points_30d']:.1f}",
            "分"
        )
    
    col5, col6, col7 = st.columns(3)
    
    with col5:
        st.metric(
            "碳减排",
            f"{summary['carbon_reduction_kg']:.1f}",
            "公斤"
        )
    
    with col6:
        st.metric(
            "相当于种树",
            summary['trees_equivalent'],
            "棵"
        )
    
    with col7:
        st.metric(
            "节约水资源",
            f"{summary['water_saved_liters']:.1f}",
            "升"
        )
    
    st.markdown("---")
    
    time_periods = report['time_periods']
    
    st.subheader("📈 时间周期对比")
    
    period_data = [
        {
            "周期": "每日",
            "回收物品": time_periods['daily']['items'],
            "获得积分": time_periods['daily']['points'],
            "活跃用户": time_periods['daily']['users']
        },
        {
            "周期": "每周",
            "回收物品": time_periods['weekly']['items'],
            "获得积分": time_periods['weekly']['points'],
            "活跃用户": time_periods['weekly']['users']
        },
        {
            "周期": "每月",
            "回收物品": time_periods['monthly']['items'],
            "获得积分": time_periods['monthly']['points'],
            "活跃用户": time_periods['monthly']['users']
        }
    ]
    
    period_df = pd.DataFrame(period_data)
    
    col_p1, col_p2 = st.columns(2)
    
    with col_p1:
        fig = px.bar(
            period_df,
            x='周期',
            y=['回收物品', '活跃用户'],
            title='回收物品与活跃用户',
            barmode='group'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col_p2:
        fig = px.line(
            period_df,
            x='周期',
            y='获得积分',
            title='积分获得趋势',
            markers=True
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    daily_trend = report.get('daily_trend', {})
    daily_data = daily_trend.get('daily_data', [])
    
    if daily_data:
        st.subheader("📊 最近7天趋势")
        
        daily_df = pd.DataFrame(daily_data)
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=daily_df['date'],
            y=daily_df['items'],
            name='回收物品',
            mode='lines+markers',
            line=dict(color='green', width=2)
        ))
        
        fig.add_trace(go.Scatter(
            x=daily_df['date'],
            y=daily_df['points'],
            name='获得积分',
            mode='lines+markers',
            line=dict(color='blue', width=2),
            yaxis='y2'
        ))
        
        fig.update_layout(
            title='每日回收趋势',
            xaxis_title='日期',
            yaxis_title='回收物品数',
            yaxis2=dict(
                title='获得积分',
                overlaying='y',
                side='right'
            ),
            legend=dict(orientation='h', yanchor='bottom', y=1.02)
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    waste_distribution = report.get('waste_distribution', {})
    dist_data = waste_distribution.get('distribution', [])
    
    if dist_data:
        st.subheader("🗂️ 垃圾类型分布")
        
        dist_df = pd.DataFrame(dist_data)
        
        col_d1, col_d2 = st.columns(2)
        
        with col_d1:
            fig = px.pie(
                dist_df,
                values='count',
                names='type',
                title='回收数量分布',
                hole=0.4
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col_d2:
            fig = px.bar(
                dist_df,
                x='type',
                y='points',
                title='积分贡献分布',
                color='percentage',
                color_continuous_scale='Viridis'
            )
            st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    hourly_pattern = report.get('hourly_pattern', {})
    hourly_data = hourly_pattern.get('hourly_pattern', [])
    
    if hourly_data:
        st.subheader("⏰ 活跃时段分析")
        
        hourly_df = pd.DataFrame(hourly_data)
        
        fig = px.bar(
            hourly_df,
            x='hour',
            y='count',
            title='24小时活动分布',
            labels={'hour': '小时', 'count': '回收数量'},
            color='count',
            color_continuous_scale='Blues'
        )
        
        fig.update_layout(
            xaxis=dict(tickmode='linear', dtick=2),
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        peak_hour = hourly_pattern.get('peak_hour', 0)
        peak_count = hourly_pattern.get('peak_count', 0)
        st.info(f"📌 最活跃时段: {peak_hour}:00 - {peak_hour+1}:00，共 {peak_count} 件回收")
    
    st.markdown("---")
    
    top_users = report.get('top_users', [])
    
    if top_users:
        st.subheader("🏆 排行榜 Top 5")
        
        leaderboard_data = []
        for i, user in enumerate(top_users, 1):
            leaderboard_data.append({
                "排名": f"#{i}",
                "用户ID": user.get('user_id', 'N/A'),
                "总积分": f"{user.get('total_points', 0):.1f}",
                "等级": f"Lv.{user.get('level', 1)}",
                "回收物品": f"{user.get('total_items_recycled', 0)} 件"
            })
        
        leaderboard_df = pd.DataFrame(leaderboard_data)
        
        st.table(leaderboard_df)
    
    st.markdown("---")
    
    col_export1, col_export2 = st.columns(2)
    
    with col_export1:
        if st.button("📥 导出JSON报告", type="primary"):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"dashboard_report_{timestamp}.json"
            dashboard.export_dashboard_data(filename, format='json')
            st.success(f"报告已导出到: {filename}")
    
    with col_export2:
        if st.button("📥 导出CSV数据"):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"dashboard_report_{timestamp}.csv"
            dashboard.export_dashboard_data(filename, format='csv')
            st.success(f"数据已导出到: {filename}")


def render_ai_assistant():
    st.title("🤖 AI助手")
    st.markdown("与智能助手对话，获取环保知识和回收指导")
    
    llm = get_llm_interface()
    user_id = get_current_user_id()
    
    initialize_session_state()
    
    st.markdown('<div class="info-box">', unsafe_allow_html=True)
    st.markdown("**💡 我可以帮您：**")
    st.markdown("- 解释垃圾分类规则")
    st.markdown("- 提供详细回收指导")
    st.markdown("- 解答环保相关问题")
    st.markdown("- 解释碳积分系统")
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    chat_container = st.container()
    
    with chat_container:
        if len(st.session_state.chat_history) == 0:
            st.markdown("### 💬 开始对话")
            st.info("请在下方输入您的问题，或选择快速问题")
        
        for i, chat in enumerate(st.session_state.chat_history):
            if chat['role'] == 'user':
                message(chat['content'], is_user=True, key=f"user_{i}")
            else:
                message(chat['content'], is_user=False, key=f"ai_{i}")
    
    st.markdown("---")
    
    st.subheader("📝 快速问题")
    
    quick_questions = [
        "碳积分是什么？怎么获取？",
        "塑料瓶应该怎么分类？",
        "电池属于什么垃圾？",
        "如何获得更多碳积分？",
        "电子垃圾应该怎么处理？"
    ]
    
    col_q1, col_q2, col_q3 = st.columns(3)
    col_q4, col_q5 = st.columns(2)
    
    quick_cols = [col_q1, col_q2, col_q3, col_q4, col_q5]
    
    for i, question in enumerate(quick_questions):
        with quick_cols[i]:
            if st.button(question, key=f"quick_{i}"):
                st.session_state.chat_history.append({
                    'role': 'user',
                    'content': question
                })
                
                with st.spinner("AI正在思考..."):
                    response = llm.generate_response(question)
                    st.session_state.chat_history.append({
                        'role': 'assistant',
                        'content': response.text
                    })
                
                st.rerun()
    
    st.markdown("---")
    
    user_input = st.chat_input("输入您的问题...", key="chat_input")
    
    if user_input:
        st.session_state.chat_history.append({
            'role': 'user',
            'content': user_input
        })
        
        with st.spinner("AI正在思考..."):
            response = llm.generate_response(user_input)
            st.session_state.chat_history.append({
                'role': 'assistant',
                'content': response.text
            })
        
        st.rerun()
    
    st.markdown("---")
    
    col_clear, col_export = st.columns(2)
    
    with col_clear:
        if st.button("🗑️ 清空对话历史"):
            st.session_state.chat_history = []
            st.success("对话历史已清空")
            st.rerun()


def render_settings():
    st.title("⚙️ 系统设置")
    st.markdown("配置系统参数和查看系统信息")
    
    config = get_config()
    
    st.markdown("---")
    
    st.subheader("📋 系统信息")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("版本", "v1.0.0")
    
    with col2:
        st.metric("Python版本", f"{sys.version_info.major}.{sys.version_info.minor}")
    
    with col3:
        st.metric("运行时间", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    
    st.markdown("---")
    
    st.subheader("🎥 摄像头设置")
    
    col_cam1, col_cam2, col_cam3 = st.columns(3)
    
    with col_cam1:
        camera_id = st.number_input(
            "摄像头ID",
            min_value=0,
            max_value=10,
            value=config.video.camera_id,
            help="通常为0表示默认摄像头"
        )
    
    with col_cam2:
        resolution = st.selectbox(
            "分辨率",
            options=["640x480", "800x600", "1280x720", "1920x1080"],
            index=0,
            help="更高分辨率可能需要更多计算资源"
        )
    
    with col_cam3:
        fps = st.slider(
            "帧率 (FPS)",
            min_value=1,
            max_value=60,
            value=config.video.fps,
            help="实时检测的帧率"
        )
    
    st.markdown("---")
    
    st.subheader("🤖 YOLO模型设置")
    
    col_yolo1, col_yolo2 = st.columns(2)
    
    with col_yolo1:
        confidence_threshold = st.slider(
            "置信度阈值",
            min_value=0.1,
            max_value=0.9,
            value=config.yolo.confidence_threshold,
            step=0.05,
            help="低于此值的检测结果将被忽略"
        )
    
    with col_yolo2:
        iou_threshold = st.slider(
            "IOU阈值",
            min_value=0.1,
            max_value=0.9,
            value=config.yolo.iou_threshold,
            step=0.05,
            help="非极大值抑制的IOU阈值"
        )
    
    model_size = st.selectbox(
        "模型大小",
        options=["nano (yolov11n.pt)", "small (yolov11s.pt)", "medium (yolov11m.pt)"],
        index=0,
        help="nano适合边缘设备，medium精度更高"
    )
    
    st.markdown("---")
    
    st.subheader("💰 碳积分设置")
    
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    
    with col_m1:
        plastic_mult = st.number_input(
            "塑料倍数",
            min_value=0.1,
            max_value=5.0,
            value=config.carbon.plastic_multiplier,
            step=0.1
        )
    
    with col_m2:
        metal_mult = st.number_input(
            "金属倍数",
            min_value=0.1,
            max_value=5.0,
            value=config.carbon.metal_multiplier,
            step=0.1
        )
    
    with col_m3:
        electronic_mult = st.number_input(
            "电子倍数",
            min_value=0.1,
            max_value=5.0,
            value=config.carbon.electronic_multiplier,
            step=0.1
        )
    
    with col_m4:
        base_points = st.number_input(
            "基础积分",
            min_value=1.0,
            max_value=100.0,
            value=config.carbon.base_points,
            step=1.0
        )
    
    st.markdown("---")
    
    st.subheader("📝 日志设置")
    
    log_level = st.selectbox(
        "日志级别",
        options=["DEBUG", "INFO", "WARNING", "ERROR"],
        index=1,
        help="DEBUG显示所有信息，ERROR只显示错误"
    )
    
    debug_mode = st.checkbox(
        "调试模式",
        value=config.debug_mode,
        help="启用后显示更详细的调试信息"
    )
    
    st.markdown("---")
    
    col_save, col_reset, col_test = st.columns(3)
    
    with col_save:
        if st.button("💾 保存设置", type="primary"):
            config.video.camera_id = camera_id
            config.video.fps = fps
            config.yolo.confidence_threshold = confidence_threshold
            config.yolo.iou_threshold = iou_threshold
            config.carbon.plastic_multiplier = plastic_mult
            config.carbon.metal_multiplier = metal_mult
            config.carbon.electronic_multiplier = electronic_mult
            config.carbon.base_points = base_points
            config.debug_mode = debug_mode
            
            config.save_to_file("config.json")
            st.success("设置已保存到 config.json")
    
    with col_reset:
        if st.button("🔄 恢复默认"):
            config = get_config()
            st.success("已恢复默认设置")
            st.rerun()
    
    with col_test:
        if st.button("🧪 系统测试"):
            with st.spinner("正在进行系统测试..."):
                test_results = run_system_tests()
                
                st.markdown("### 测试结果")
                
                for test_name, result in test_results.items():
                    if result['success']:
                        st.success(f"✅ {test_name}: {result['message']}")
                    else:
                        st.error(f"❌ {test_name}: {result['message']}")


def run_system_tests() -> Dict[str, Dict]:
    results = {}
    
    classifier = get_classifier()
    if classifier:
        results['YOLO模型'] = {
            'success': True,
            'message': '模型加载成功' if classifier.model else '使用模拟模式'
        }
    else:
        results['YOLO模型'] = {
            'success': False,
            'message': '模型加载失败'
        }
    
    llm = get_llm_interface()
    if llm:
        results['LLM接口'] = {
            'success': True,
            'message': 'LLM可用' if llm._get_client() else '使用模拟模式'
        }
    else:
        results['LLM接口'] = {
            'success': False,
            'message': 'LLM初始化失败'
        }
    
    carbon = get_carbon_manager()
    if carbon:
        results['碳积分系统'] = {
            'success': True,
            'message': '数据库连接正常'
        }
    else:
        results['碳积分系统'] = {
            'success': False,
            'message': '数据库连接失败'
        }
    
    dashboard = get_dashboard()
    if dashboard:
        results['数据看板'] = {
            'success': True,
            'message': '看板功能正常'
        }
    else:
        results['数据看板'] = {
            'success': False,
            'message': '看板初始化失败'
        }
    
    return results


def main():
    initialize_session_state()
    
    page = render_sidebar()
    
    if page == "🏠 首页":
        render_home_page()
    elif page == "📷 实时检测":
        render_real_time_detection()
    elif page == "📤 图像上传":
        render_image_upload()
    elif page == "💰 碳积分":
        render_carbon_points()
    elif page == "📊 数据看板":
        render_dashboard()
    elif page == "🤖 AI助手":
        render_ai_assistant()
    elif page == "⚙️ 设置":
        render_settings()


if __name__ == "__main__":
    main()
