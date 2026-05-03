import os
import sys
import json
import time
import random
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
from contextlib import contextmanager

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.core.logger import get_logger, get_performance_monitor
from src.core.config import get_config, LLMConfig


logger = get_logger("LLMInterface")
config = get_config()


@dataclass
class InteractionResponse:
    text: str
    action: str
    confidence: float
    carbon_impact: Optional[float]
    recycling_suggestion: Optional[str]
    emotional_response: str
    timestamp: datetime = field(default_factory=datetime.now)
    model_used: str = "unknown"
    response_time_ms: float = 0.0
    is_simulated: bool = False


@dataclass
class ConversationHistory:
    messages: List[Dict[str, Any]] = field(default_factory=list)
    max_length: int = 10
    
    def add_message(self, role: str, content: str, **kwargs):
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            **kwargs
        }
        self.messages.append(message)
        
        while len(self.messages) > self.max_length:
            self.messages.pop(0)
    
    def get_formatted_messages(self) -> List[Dict[str, str]]:
        return [
            {"role": msg["role"], "content": msg["content"]}
            for msg in self.messages
        ]
    
    def clear(self):
        self.messages.clear()


class LLMInterface:
    def __init__(
        self,
        config_override: Optional[LLMConfig] = None,
        enable_performance_monitor: bool = True
    ):
        self.logger = get_logger("LLMInterface")
        self.perf_monitor = get_performance_monitor(self.logger) if enable_performance_monitor else None
        
        self.llm_config = config_override or config.llm
        
        self.api_key = self.llm_config.api_key
        self.model = self.llm_config.model
        self.temperature = self.llm_config.temperature
        self.max_tokens = self.llm_config.max_tokens
        self.request_timeout = self.llm_config.request_timeout
        self.max_retries = self.llm_config.max_retries
        self.retry_delay = self.llm_config.retry_delay
        
        self.system_prompt = """你是一个智能垃圾分类与碳积分导视系统的AI助手，名叫"绿小助"。

你的职责是：
1. 帮助用户识别和分类垃圾
2. 提供详细的回收指导
3. 解释碳积分系统
4. 激励用户的环保行为
5. 回答关于环保和回收的问题

垃圾类型及对应的积分倍率：
- 塑料 (plastic): ×1.2倍
- 纸张 (paper): ×1.0倍  
- 金属 (metal): ×1.5倍
- 玻璃 (glass): ×1.3倍
- 厨余/有机 (organic): ×0.8倍
- 电子 (electronic): ×2.0倍（最高奖励）
- 有害 (hazardous): ×0.5倍
- 其他 (other): ×0.3倍

用户等级：
- Lv.1 环保新手: 0-99积分
- Lv.2 绿色参与者: 100-499积分
- Lv.3 环保达人: 500-1999积分
- Lv.4 地球卫士: 2000-4999积分
- Lv.5 传奇守护者: 5000+积分

请用友好、鼓励的语气回复用户，经常使用emoji表情符号来增加亲和力。
积极肯定用户的环保行为，激励他们继续保持。"""
        
        self._client: Optional[Any] = None
        self._is_simulated = False
        self._conversation_history = ConversationHistory(max_length=self.llm_config.max_history_length)
        
        self._request_count = 0
        self._successful_requests = 0
        self._failed_requests = 0
        self._total_response_time_ms = 0.0
        
        self._init_client()
    
    def _init_client(self):
        self.logger.info(
            "Initializing LLMInterface",
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        
        if not self.api_key or self.api_key == "your-openai-api-key" or not self.api_key.strip():
            self.logger.warning(
                "No valid API key found, falling back to simulated mode",
                api_key_provided=bool(self.api_key and self.api_key != "your-openai-api-key")
            )
            self._fallback_to_simulated()
            return
        
        try:
            from openai import OpenAI
            
            self._client = OpenAI(
                api_key=self.api_key,
                timeout=self.request_timeout
            )
            
            self._is_simulated = False
            self.logger.info(
                "OpenAI client initialized successfully",
                model=self.model
            )
            
        except ImportError:
            self.logger.error("openai package not installed")
            self._fallback_to_simulated()
        except Exception as e:
            self.logger.log_exception("Failed to initialize OpenAI client", e)
            self._fallback_to_simulated()
    
    def _fallback_to_simulated(self):
        self._is_simulated = True
        self._client = None
        
        self.logger.warning(
            "Falling back to simulated LLM mode",
            reason="Client initialization failed"
        )
        
        print("=" * 60)
        print("⚠️  警告：LLM模块运行在模拟模式")
        print("    AI助手将使用预定义的智能回复")
        print("    要启用真实的GPT-4对话，请：")
        print("    1. 安装 openai 包: pip install openai")
        print("    2. 在 .env 文件中配置有效的 OPENAI_API_KEY")
        print("=" * 60)
    
    def is_simulated(self) -> bool:
        return self._is_simulated
    
    def get_status(self) -> Dict[str, Any]:
        avg_response_time = self._total_response_time_ms / self._successful_requests if self._successful_requests > 0 else 0.0
        
        return {
            "client_initialized": self._client is not None,
            "is_simulated": self._is_simulated,
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "request_count": self._request_count,
            "successful_requests": self._successful_requests,
            "failed_requests": self._failed_requests,
            "success_rate": self._successful_requests / self._request_count if self._request_count > 0 else 0.0,
            "avg_response_time_ms": avg_response_time,
            "conversation_history_length": len(self._conversation_history.messages)
        }
    
    def _get_client(self) -> Optional[Any]:
        return self._client
    
    def generate_response(
        self,
        user_input: str,
        context: Optional[Dict[str, Any]] = None,
        detected_objects: Optional[List[Dict]] = None
    ) -> InteractionResponse:
        self._request_count += 1
        
        if not user_input or not user_input.strip():
            self.logger.warning("Empty user input")
            return self._create_error_response("请输入您的问题或指令。")
        
        if self.perf_monitor:
            self.perf_monitor.start_timer("llm_request")
        
        start_time = time.time()
        
        try:
            client = self._get_client()
            
            if client is None or self._is_simulated:
                response = self._simulate_response(user_input, context, detected_objects)
                response_time_ms = (time.time() - start_time) * 1000
                response.response_time_ms = response_time_ms
                response.is_simulated = True
                
                self._successful_requests += 1
                self._total_response_time_ms += response_time_ms
                
                return response
            
            response = self._make_api_request(user_input, context, detected_objects)
            response_time_ms = (time.time() - start_time) * 1000
            response.response_time_ms = response_time_ms
            response.is_simulated = False
            
            self._successful_requests += 1
            self._total_response_time_ms += response_time_ms
            
            if self.perf_monitor:
                self.perf_monitor.stop_timer(
                    "llm_request",
                    model=self.model,
                    response_time_ms=response_time_ms
                )
            
            self.logger.debug(
                "LLM request completed",
                model=self.model,
                response_time_ms=response_time_ms,
                detected_objects_count=len(detected_objects) if detected_objects else 0
            )
            
            return response
            
        except Exception as e:
            self._failed_requests += 1
            response_time_ms = (time.time() - start_time) * 1000
            
            self.logger.log_exception(
                "LLM request failed",
                e,
                user_input_length=len(user_input),
                response_time_ms=response_time_ms
            )
            
            fallback_response = self._simulate_response(user_input, context, detected_objects)
            fallback_response.response_time_ms = response_time_ms
            fallback_response.is_simulated = True
            
            return fallback_response
    
    def _make_api_request(
        self,
        user_input: str,
        context: Optional[Dict[str, Any]] = None,
        detected_objects: Optional[List[Dict]] = None
    ) -> InteractionResponse:
        messages = [
            {"role": "system", "content": self.system_prompt}
        ]
        
        if self.llm_config.enable_conversation_history:
            historical = self._conversation_history.get_formatted_messages()
            messages.extend(historical)
        
        if context:
            context_text = "\n".join([f"{k}: {v}" for k, v in context.items()])
            messages.append({
                "role": "system", 
                "content": f"当前上下文信息:\n{context_text}"
            })
        
        if detected_objects:
            objects_text = json.dumps(detected_objects, ensure_ascii=False, indent=2)
            messages.append({
                "role": "system",
                "content": f"视觉检测到的物体:\n{objects_text}\n\n请基于这些检测结果提供指导。"
            })
        
        messages.append({"role": "user", "content": user_input})
        
        for attempt in range(self.max_retries):
            try:
                self.logger.debug(
                    "Making API request",
                    attempt=attempt + 1,
                    max_attempts=self.max_retries,
                    messages_count=len(messages)
                )
                
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    top_p=self.llm_config.top_p,
                    frequency_penalty=self.llm_config.frequency_penalty,
                    presence_penalty=self.llm_config.presence_penalty
                )
                
                ai_response = response.choices[0].message.content
                
                if self.llm_config.enable_conversation_history:
                    self._conversation_history.add_message("user", user_input)
                    self._conversation_history.add_message("assistant", ai_response)
                
                return self._parse_llm_response(ai_response, detected_objects)
                
            except Exception as e:
                if attempt < self.max_retries - 1:
                    delay = self.retry_delay * (2 ** attempt)
                    self.logger.warning(
                        "API request failed, retrying",
                        attempt=attempt + 1,
                        max_attempts=self.max_retries,
                        delay_seconds=delay,
                        error=str(e)
                    )
                    time.sleep(delay)
                else:
                    self.logger.log_exception("All API retry attempts failed", e)
                    raise
    
    def _parse_llm_response(
        self,
        response_text: str,
        detected_objects: Optional[List[Dict]]
    ) -> InteractionResponse:
        total_carbon = 0.0
        recycling_suggestion = ""
        
        if detected_objects:
            for obj in detected_objects:
                total_carbon += obj.get("carbon_points", 0)
            
            recycling_suggestion = "请将这些物品放入对应的垃圾桶"
        
        action = "inform"
        if detected_objects:
            action = "guide"
        elif "积分" in response_text or "碳积分" in response_text:
            action = "points_info"
        elif "分类" in response_text or "回收" in response_text:
            action = "guide"
        
        emotional_response = "neutral"
        positive_keywords = ["太棒了", "感谢", "好", "优秀", "继续", "加油", "棒", "赞"]
        for keyword in positive_keywords:
            if keyword in response_text:
                emotional_response = "positive"
                break
        
        return InteractionResponse(
            text=response_text,
            action=action,
            confidence=0.9,
            carbon_impact=total_carbon if detected_objects else None,
            recycling_suggestion=recycling_suggestion if detected_objects else None,
            emotional_response=emotional_response,
            model_used=self.model
        )
    
    def _simulate_response(
        self,
        user_input: str,
        context: Optional[Dict[str, Any]] = None,
        detected_objects: Optional[List[Dict]] = None
    ) -> InteractionResponse:
        self.logger.debug(
            "Generating simulated response",
            user_input_length=len(user_input),
            detected_objects_count=len(detected_objects) if detected_objects else 0
        )
        
        if detected_objects and len(detected_objects) > 0:
            return self._simulate_detection_response(detected_objects)
        
        return self._simulate_general_response(user_input)
    
    def _simulate_detection_response(
        self,
        detected_objects: List[Dict]
    ) -> InteractionResponse:
        total_carbon = sum(o.get("carbon_points", 0) for o in detected_objects)
        
        objects_summary = []
        for obj in detected_objects:
            class_name = obj.get("class_name", "物品")
            waste_type = obj.get("waste_type", "other")
            guide = obj.get("recycling_guide", "请放入合适的垃圾桶")
            points = obj.get("carbon_points", 0)
            
            objects_summary.append(
                f"📦 {class_name} ({waste_type})\n   💡 {guide}\n   💰 +{points:.1f} 积分"
            )
        
        objects_text = "\n\n".join(objects_summary)
        
        encouragement = random.choice([
            "太棒了！您正在为地球做出贡献 🌍",
            "继续保持这种环保行为！🌱",
            "您的努力让世界更美好！✨",
            "感谢您对环保事业的支持！💚"
        ])
        
        response_text = f"""🌿 检测分析结果

{objects_text}

💰 本次可获得碳积分: +{total_carbon:.1f} 分

{encouragement}

您还有其他问题吗？我可以为您提供更多环保建议。"""
        
        return InteractionResponse(
            text=response_text,
            action="guide",
            confidence=0.85,
            carbon_impact=total_carbon,
            recycling_suggestion=detected_objects[0].get("recycling_guide") if detected_objects else None,
            emotional_response="positive",
            model_used="simulated"
        )
    
    def _simulate_general_response(
        self,
        user_input: str
    ) -> InteractionResponse:
        user_input_lower = user_input.lower()
        
        if "积分" in user_input_lower or "碳积分" in user_input_lower:
            return self._create_points_response()
        
        elif "等级" in user_input_lower or "级别" in user_input_lower:
            return self._create_levels_response()
        
        elif "垃圾" in user_input_lower or "分类" in user_input_lower or "回收" in user_input_lower:
            return self._create_recycling_guide_response()
        
        elif "环保" in user_input_lower or "环境" in user_input_lower or "地球" in user_input_lower:
            return self._create_eco_tips_response()
        
        elif "你好" in user_input_lower or "您好" in user_input_lower or "hi" in user_input_lower or "hello" in user_input_lower:
            return self._create_greeting_response()
        
        elif "帮助" in user_input_lower or "help" in user_input_lower or "功能" in user_input_lower:
            return self._create_help_response()
        
        return self._create_default_response(user_input)
    
    def _create_points_response(self) -> InteractionResponse:
        response_text = """💰 关于碳积分系统

碳积分是我们系统对您环保行为的奖励机制！

📊 积分获取规则：
- 基础积分: 每件物品 10 分
- 根据垃圾类型有不同倍率：
  • 塑料: ×1.2倍 = 12分
  • 纸张: ×1.0倍 = 10分  
  • 金属: ×1.5倍 = 15分
  • 玻璃: ×1.3倍 = 13分
  • 厨余: ×0.8倍 = 8分
  • 电子: ×2.0倍 = 20分（最高奖励！）
  • 有害: ×0.5倍 = 5分
  • 其他: ×0.3倍 = 3分

🎁 积分用途：
- 兑换优惠券
- 参与环保活动
- 社区环保排名
- 兑换小礼品

还有其他问题吗？🌱"""
        
        return InteractionResponse(
            text=response_text,
            action="points_info",
            confidence=0.9,
            carbon_impact=None,
            recycling_suggestion=None,
            emotional_response="positive",
            model_used="simulated"
        )
    
    def _create_levels_response(self) -> InteractionResponse:
        response_text = """🏆 用户等级体系

共有5个等级，根据累计积分自动升级：

⭐ Lv.1 环保新手
   积分范围: 0 - 99
   新用户初始等级

⭐⭐ Lv.2 绿色参与者
   积分范围: 100 - 499
   开始您的环保之旅！

⭐⭐⭐ Lv.3 环保达人
   积分范围: 500 - 1999
   您已经是环保专家了！

⭐⭐⭐⭐ Lv.4 地球卫士
   积分范围: 2000 - 4999
   真正的环保英雄！

⭐⭐⭐⭐⭐ Lv.5 传奇守护者
   积分范围: 5000+
   最高荣誉等级！

继续努力，升级您的环保等级！🌍"""
        
        return InteractionResponse(
            text=response_text,
            action="inform",
            confidence=0.9,
            carbon_impact=None,
            recycling_suggestion=None,
            emotional_response="positive",
            model_used="simulated"
        )
    
    def _create_recycling_guide_response(self) -> InteractionResponse:
        response_text = """♻️ 垃圾分类指南

我可以帮您识别和分类各种垃圾！

📦 主要垃圾类型：

1️⃣ **塑料 (plastic)** ×1.2倍
   - 瓶子、袋子、容器
   - 放入可回收塑料垃圾桶

2️⃣ **纸张 (paper)** ×1.0倍
   - 书籍、纸箱、报纸
   - 放入可回收纸张垃圾桶

3️⃣ **金属 (metal)** ×1.5倍
   - 罐头、金属制品
   - 放入金属垃圾桶

4️⃣ **玻璃 (glass)** ×1.3倍
   - 瓶子、罐子
   - 放入玻璃垃圾桶

5️⃣ **厨余 (organic)** ×0.8倍
   - 食物残渣、果皮
   - 放入厨余垃圾桶

6️⃣ **电子 (electronic)** ×2.0倍
   - 手机、电脑、充电器
   - ⚠️ 需要送到专门回收点

7️⃣ **有害 (hazardous)** ×0.5倍
   - 电池、化学品、药品
   - ⚠️ 危险！需要特殊处理

💡 小贴士：将物品放在摄像头前，我可以自动帮您识别！

还有什么想了解的吗？🌱"""
        
        return InteractionResponse(
            text=response_text,
            action="guide",
            confidence=0.9,
            carbon_impact=None,
            recycling_suggestion=None,
            emotional_response="helpful",
            model_used="simulated"
        )
    
    def _create_eco_tips_response(self) -> InteractionResponse:
        tips = random.choice([
            """🌍 环保小贴士

1️⃣ **减少使用一次性用品**
   - 带自己的购物袋
   - 使用可重复使用的水瓶
   - 拒绝一次性吸管和餐具

2️⃣ **节约用水**
   - 关闭不使用的水龙头
   - 缩短淋浴时间
   - 收集雨水浇花

3️⃣ **节约能源**
   - 关闭不使用的电器
   - 使用LED灯泡
   - 夏天空调温度不低于26°C

4️⃣ **正确分类垃圾**
   - 使用我们的系统帮助识别
   - 洗净可回收物品
   - 压扁节省空间

5️⃣ **绿色出行**
   - 步行或骑行短途
   - 乘坐公共交通
   - 拼车出行

每一个小动作都能让地球变得更好！💚""",
            
            """🌱 环保生活小建议

🏠 在家：
• 使用节能电器
• 随手关灯关水
• 堆肥处理厨余垃圾

🛒 购物：
• 购买本地产品
• 选择散装商品
• 拒绝过度包装

📦 物品使用：
• 修复而不是丢弃
• 捐赠不用的物品
• 重复使用容器

🌳 户外：
• 种植绿色植物
• 参与社区清洁
• 保护野生动物

您正在做出改变！继续加油！✨"""
        ])
        
        return InteractionResponse(
            text=tips,
            action="inform",
            confidence=0.9,
            carbon_impact=None,
            recycling_suggestion=None,
            emotional_response="positive",
            model_used="simulated"
        )
    
    def _create_greeting_response(self) -> InteractionResponse:
        greetings = [
            """您好！我是绿小助 🌱

我是您的智能环保助手，可以帮您：

📷 识别和分类垃圾
💰 查询和管理碳积分
💡 提供回收指导
🌍 分享环保知识

将物品放在摄像头前，我可以自动识别！
或者直接告诉我您需要什么帮助。😊""",
            
            """你好！欢迎使用绿色足迹系统 🌿

我是绿小助，您的环保伙伴。

我可以帮您：
1️⃣ 识别垃圾并提供分类指导
2️⃣ 查询您的碳积分和等级
3️⃣ 分享环保小知识
4️⃣ 回答关于回收的问题

今天您想做什么呢？💚"""
        ]
        
        return InteractionResponse(
            text=random.choice(greetings),
            action="greet",
            confidence=0.9,
            carbon_impact=None,
            recycling_suggestion=None,
            emotional_response="friendly",
            model_used="simulated"
        )
    
    def _create_help_response(self) -> InteractionResponse:
        response_text = """📖 帮助指南

我是绿小助，您的智能环保助手！

🔧 **主要功能**：

1️⃣ **垃圾识别**
   - 将物品放在摄像头前
   - 系统会自动识别并分类
   - 显示碳积分奖励

2️⃣ **碳积分查询**
   - 问"我的积分是多少"
   - 了解积分规则和等级体系
   - 查看如何获取更多积分

3️⃣ **回收指导**
   - 问"如何分类塑料瓶"
   - 获取详细的回收方法
   - 了解各类垃圾的处理方式

4️⃣ **环保知识**
   - 问"有什么环保建议"
   - 学习日常环保小技巧
   - 了解环保知识

💡 **使用技巧**：
- 用自然语言提问，我会理解您的需求
- 如果有检测到的物品，我会基于检测结果提供建议
- 随时可以问"帮助"查看此指南

还有什么想了解的吗？🌱"""
        
        return InteractionResponse(
            text=response_text,
            action="help",
            confidence=0.9,
            carbon_impact=None,
            recycling_suggestion=None,
            emotional_response="helpful",
            model_used="simulated"
        )
    
    def _create_default_response(self, user_input: str) -> InteractionResponse:
        responses = [
            f"""我理解您的问题："{user_input}"

作为您的环保助手，我可以帮您：

📷 识别和分类垃圾
💰 管理碳积分
💡 提供回收指导
🌍 分享环保知识

请告诉我您具体需要什么帮助，或者将物品放在摄像头前让我识别！🌱""",
            
            f"""您提到了："{user_input}"

我是绿小助，专注于环保和垃圾分类领域。

我可以帮您：
1️⃣ 将物品放在摄像头前进行识别
2️⃣ 询问关于碳积分的问题
3️⃣ 获取垃圾分类指导
4️⃣ 学习环保知识

您需要我帮您做什么呢？💚"""
        ]
        
        return InteractionResponse(
            text=random.choice(responses),
            action="inform",
            confidence=0.8,
            carbon_impact=None,
            recycling_suggestion=None,
            emotional_response="neutral",
            model_used="simulated"
        )
    
    def _create_error_response(self, message: str) -> InteractionResponse:
        return InteractionResponse(
            text=message,
            action="error",
            confidence=0.0,
            carbon_impact=None,
            recycling_suggestion=None,
            emotional_response="neutral",
            model_used="error"
        )
    
    def generate_recycling_guide(
        self,
        waste_type: str,
        item_description: str
    ) -> str:
        self.logger.info(
            "Generating recycling guide",
            waste_type=waste_type,
            item_description=item_description
        )
        
        guides = {
            "plastic": f"""♻️ 塑料回收指南

您的{item_description}属于塑料制品，请按以下步骤处理：

1️⃣ **清洁物品**
   - 倒空内容物
   - 去除残留物
   - 简单冲洗

2️⃣ **压缩体积**
   - 压扁瓶子
   - 折叠容器
   - 节省回收空间

3️⃣ **正确投放**
   - 放入【可回收塑料】垃圾桶
   - 保持干燥
   - 与其他垃圾分开

💡 环保小贴士：
• 塑料需要数百年才能降解
• 正确回收可减少海洋污染
• 每次回收可节省约0.5升石油
• 选择可重复使用的替代品

继续保持环保行为！🌱""",
            
            "paper": f"""♻️ 纸张回收指南

您的{item_description}属于纸制品：

1️⃣ **保持干燥**
   - 避免水渍
   - 防止油污污染
   - 单独存放

2️⃣ **整理堆叠**
   - 去除胶带和订书钉
   - 平整放置
   - 按类型分类

3️⃣ **正确投放**
   - 放入【可回收纸张】垃圾桶
   - 或送到专门回收点

💡 环保小贴士：
• 回收1吨纸可节约17棵树
• 造纸是高耗能行业
• 双面打印减少纸张使用
• 电子文档替代纸质

您正在拯救森林！🌳""",
            
            "metal": f"""♻️ 金属回收指南

您的{item_description}属于金属制品：

1️⃣ **清空内容**
   - 倒空残留物
   - 去除标签（可选）
   - 简单清洁

2️⃣ **压缩处理**
   - 压扁铝罐
   - 折叠金属片
   - 节省空间

3️⃣ **正确投放**
   - 放入【金属】垃圾桶
   - 或送到专门回收点

💡 环保小贴士：
• 金属可无限次循环利用
• 回收铝罐节省95%能源
• 减少采矿需求
• 保护自然资源

太棒了！继续保持！✨""",
            
            "glass": f"""♻️ 玻璃回收指南

您的{item_description}属于玻璃制品：

1️⃣ **清洁处理**
   - 倒空内容物
   - 简单冲洗
   - 去除瓶盖（金属盖单独回收）

2️⃣ **小心处理**
   - 保持完整
   - 小心破碎
   - 避免尖锐边缘

3️⃣ **正确投放**
   - 放入【玻璃】垃圾桶
   - 按颜色分类（如要求）

💡 环保小贴士：
• 玻璃可100%循环利用
• 回收玻璃减少采矿
• 节省原材料
• 玻璃制品易碎，请小心处理

感谢您的环保行为！💚""",
            
            "organic": f"""♻️ 厨余/有机垃圾指南

您的{item_description}属于厨余/有机垃圾：

1️⃣ **沥干水分**
   - 去除多余水分
   - 减少异味
   - 便于处理

2️⃣ **正确投放**
   - 放入专用厨余垃圾桶
   - 使用可降解垃圾袋
   - 定期清理

3️⃣ **可选处理**
   - 家庭堆肥
   - 蚯蚓养殖
   - 制作酵素

💡 环保小贴士：
• 厨余垃圾可转化为肥料
• 减少填埋产生的甲烷
• 堆肥改善土壤质量
• 培育绿植

变废为宝！🌱""",
            
            "electronic": f"""⚠️ 电子废弃物处理指南

您的{item_description}属于电子废弃物，请特别注意：

🚨 **重要提示**：
这是特殊垃圾，不能放入普通垃圾桶！

✅ **正确处理方法**：
1️⃣ **专门回收点**
   - 送到电子废弃物回收中心
   - 参加厂商回收计划
   - 联系当地环保部门

2️⃣ **数据安全**
   - 备份重要数据
   - 恢复出厂设置
   - 删除敏感信息

3️⃣ **物理安全**
   - 保持原包装
   - 防止电池泄漏
   - 避免破碎

💡 环保小贴士：
• 电子垃圾含有重金属
• 不当处理污染土壤和水源
• 可回收珍贵金属资源
• 减少采矿需求

保护环境，人人有责！🌍""",
            
            "hazardous": f"""⚠️ 有害垃圾处理指南

您的{item_description}属于有害垃圾，需要安全处理：

🚨 **危险警告**：
这类垃圾可能含有毒有害物质，需要特殊处理！

✅ **正确处理方法**：
1️⃣ **保持原样**
   - 保持原包装
   - 防止泄漏
   - 避免破损

2️⃣ **专门投放**
   - 送到有害垃圾收集点
   - 咨询当地环保部门
   - 参加社区回收活动

3️⃣ **安全存放**
   - 远离儿童
   - 避免高温
   - 分开存放

💡 环保小贴士：
• 有害垃圾污染环境
• 正确处理保护生态
• 减少使用有害化学品
• 选择环保替代品

安全第一，环保第二！💚""",
            
            "other": f"""♻️ 其他垃圾处理指南

您的{item_description}暂时归类为其他垃圾。

📋 **处理建议**：
1️⃣ 放入【其他】垃圾桶
2️⃣ 保持干燥
3️⃣ 避免与可回收物混合

💡 **环保建议**：
• 考虑是否可以减少使用
• 寻找可回收的替代品
• 咨询专业人员确认分类

减少垃圾从源头开始！
- 拒绝一次性用品
- 选择耐用产品
- 重复使用比回收更好

继续探索更环保的生活方式！🌱"""
        }
        
        return guides.get(waste_type, guides["other"])
    
    def generate_carbon_report(self, user_stats: Dict) -> str:
        self.logger.info(
            "Generating carbon report",
            user_stats_keys=list(user_stats.keys())
        )
        
        total_points = user_stats.get("total_carbon_points", 0)
        items_recycled = user_stats.get("items_recycled", 0)
        by_type = user_stats.get("by_type", {})
        level = user_stats.get("level", 1)
        streak_days = user_stats.get("streak_days", 0)
        
        level_names = {
            1: "环保新手",
            2: "绿色参与者",
            3: "环保达人",
            4: "地球卫士",
            5: "传奇守护者"
        }
        
        type_summary = ""
        if by_type:
            type_summary = "📦 分类统计：\n"
            for waste_type, data in by_type.items():
                count = data.get('count', 0)
                points = data.get('total_carbon_points', 0)
                type_summary += f"  • {waste_type}: {count}件, +{points:.1f}积分\n"
        
        trees_equivalent = int(total_points / 10)
        carbon_reduction_kg = total_points * 0.1
        water_saved_liters = total_points * 0.5
        
        level_name = level_names.get(level, "环保新手")
        
        encouragement = ""
        if total_points >= 5000:
            encouragement = "🏆 您是真正的环保英雄！地球感谢您的贡献！"
        elif total_points >= 2000:
            encouragement = "⭐ 出色的环保成绩！继续保持！"
        elif total_points >= 500:
            encouragement = "🌟 很棒的进步！继续努力！"
        elif total_points >= 100:
            encouragement = "💪 良好的开始！继续您的环保之旅！"
        else:
            encouragement = "🌱 每一步都很重要！继续保持环保行为！"
        
        report = f"""🟢 您的碳积分报告

📊 总体数据：
• 累计碳积分：{total_points:.1f} 分
• 回收物品数量：{items_recycled} 件
• 当前等级：Lv.{level} {level_name}
• 连续天数：{streak_days} 天

{type_summary}
🌍 环保贡献：
• 相当于种植了 {trees_equivalent} 棵树
• 减少了约 {carbon_reduction_kg:.1f} 公斤碳排放
• 节约了约 {water_saved_liters:.1f} 升水资源

🎯 {encouragement}

您的环保行为正在改变世界 🌱"""
        
        return report
    
    def clear_conversation_history(self):
        self._conversation_history.clear()
        self.logger.info("Conversation history cleared")
    
    def get_conversation_history(self) -> List[Dict[str, Any]]:
        return self._conversation_history.messages.copy()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.logger.info(
            "LLMInterface context exited",
            status=self.get_status()
        )
        if exc_type:
            self.logger.log_exception("Exception during LLM operation", exc_val)
        return False
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        avg_response_time = self._total_response_time_ms / self._successful_requests if self._successful_requests > 0 else 0.0
        
        metrics = {
            "request_count": self._request_count,
            "successful_requests": self._successful_requests,
            "failed_requests": self._failed_requests,
            "success_rate": self._successful_requests / self._request_count if self._request_count > 0 else 0.0,
            "avg_response_time_ms": avg_response_time,
            "is_simulated": self._is_simulated,
            "model": self.model
        }
        
        if self.perf_monitor:
            metrics["performance_monitor"] = self.perf_monitor.get_metrics_summary()
        
        return metrics
