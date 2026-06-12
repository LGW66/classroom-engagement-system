#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通用AI服务抽象层

该模块提供了一个统一的AI服务接口，支持多种AI模型：
- Ollama (本地部署模型)
- OpenAI API
- 阿里云通义千问

设计模式：策略模式 + 工厂模式
通过统一的接口抽象不同AI服务的差异，使上层代码无需关心具体实现。

主要组件：
1. BaseAIService: AI服务基类，定义标准接口
2. 具体服务实现类：OllamaService, OpenAIService, QianWenService
3. AIProvider: 服务提供者管理器，负责服务注册和选择

使用方式：
```python
from ai_provider import ai_provider, init_default_services

# 初始化默认服务
init_default_services()

# 选择服务
ai_provider.select_service('ollama')

# 使用AI功能
report = ai_provider.generate_report(analysis_data)
```
"""

import os
from typing import Dict, Any, Optional

class BaseAIService:
    """
    AI服务基类
    
    定义所有AI服务必须实现的接口方法，确保不同服务之间的兼容性。
    
    子类需要实现：
    - generate_report(): 生成分析报告
    - query(): 自然语言查询
    - get_suggestion(): 获取建议
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化服务
        
        参数：
            config: 配置字典，包含服务所需的参数（如API Key、模型名称等）
        """
        self.config = config
        self.available = False  # 服务是否可用
    
    def is_available(self) -> bool:
        """检查服务是否可用"""
        return self.available
    
    def generate_report(self, analysis_data: Dict[str, Any]) -> str:
        """
        生成分析报告
        
        参数：
            analysis_data: 分析数据字典，包含专注度、行为统计等信息
        
        返回：
            生成的报告文本
        """
        raise NotImplementedError
    
    def query(self, question: str, context: Dict[str, Any]) -> str:
        """
        自然语言查询
        
        参数：
            question: 用户问题
            context: 查询上下文数据
        
        返回：
            回答文本
        """
        raise NotImplementedError
    
    def get_suggestion(self, current_state: Dict[str, Any]) -> str:
        """
        获取实时建议
        
        参数：
            current_state: 当前状态数据
        
        返回：
            建议文本
        """
        raise NotImplementedError
    
    def general_query(self, question: str) -> str:
        """
        通用问答（可回答任何问题，不限于监测内容）
        
        参数：
            question: 用户问题
        
        返回：
            回答文本
        """
        raise NotImplementedError

class OllamaService(BaseAIService):
    """
    Ollama本地服务实现
    
    使用本地部署的Ollama运行大语言模型（如Qwen、Llama等）。
    优点：数据隐私保护好，无需网络连接
    缺点：需要本地硬件资源支持
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.model_name = config.get('model', 'qwen2.5:7b')  # 默认使用Qwen 2.5 7B
        self.base_url = config.get('base_url', 'http://localhost:11434/v1')  # Ollama默认地址
        
        try:
            from openai import OpenAI
            self.client = OpenAI(
                base_url=self.base_url,
                api_key="ollama"  # Ollama固定API Key
            )
            self.available = True
        except ImportError:
            self.client = None
            self.available = False
    
    def _call_api(self, messages: list, max_tokens: int = 500, temperature: float = 0.7) -> str:
        """
        内部方法：调用Ollama API
        
        参数：
            messages: 消息列表，格式为[{"role": "system/user", "content": "..."}]
            max_tokens: 最大token数
            temperature: 温度参数，控制输出随机性
        
        返回：
            AI响应文本
        """
        if not self.client:
            return "Ollama服务不可用"
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Ollama调用失败: {str(e)}"
    
    def generate_report(self, analysis_data: Dict[str, Any]) -> str:
        """
        生成课堂分析报告
        
        基于分析数据生成详细的报告，包括：
        - 课堂整体表现分析
        - 存在的问题
        - 改进建议
        - 需要关注的学生
        """
        # 构建提示词
        prompt = f"""
基于以下课堂专注度分析数据，生成一份详细的分析报告：

## 数据概况
- 平均专注度：{analysis_data.get('avg_engagement', 0):.1%}
- 总监测帧数：{analysis_data.get('total_frames', 0)}
- 监测学生数：{analysis_data.get('student_count', 0)}

## 行为分布
{self._format_dict(analysis_data.get('behavior_counts', {}))}

## 学生统计
{self._format_list(analysis_data.get('student_summary', []))}

请生成：
1. 课堂整体表现分析（100字以内）
2. 存在的具体问题
3. 针对性和可操作的改进建议
4. 需要重点关注的学生（如有）

请用中文，专业且易于理解。
"""
        messages = [
            {"role": "system", "content": "你是一位专业的教育分析师，擅长分析课堂学生行为数据。"},
            {"role": "user", "content": prompt}
        ]
        return self._call_api(messages, max_tokens=1000)
    
    def query(self, question: str, context: Dict[str, Any]) -> str:
        """
        自然语言查询
        
        根据提供的上下文数据回答用户问题
        """
        prompt = f"""
用户问题：{question}

分析数据背景：
{self._format_dict(context)}

请根据以上数据，用自然语言回答用户的问题。如果问题涉及具体数字，请从数据中计算。
"""
        messages = [
            {"role": "system", "content": "你是一位专业的教育助手，擅长回答关于课堂分析的问题。"},
            {"role": "user", "content": prompt}
        ]
        return self._call_api(messages, max_tokens=500, temperature=0.5)
    
    def get_suggestion(self, current_state: Dict[str, Any]) -> str:
        """
        获取实时教学建议
        
        根据当前课堂状态提供简短、实用的建议
        """
        prompt = f"""
作为教育助手，分析当前课堂状态并给出建议：

当前状态：
- 检测到学生数：{current_state.get('student_count', 0)}
- 当前专注度：{current_state.get('engagement', 0):.1%}
- 需要关注的学生数：{current_state.get('need_attention', 0)}
- 主要问题行为：{current_state.get('main_issues', '无')}

请给出简短、实用的教学建议（不超过100字）。
"""
        messages = [
            {"role": "system", "content": "你是一位经验丰富的教师，擅长实时课堂管理。"},
            {"role": "user", "content": prompt}
        ]
        return self._call_api(messages, max_tokens=150, temperature=0.6)
    
    def general_query(self, question: str) -> str:
        """
        通用问答（可回答任何问题，不限于监测内容）
        
        支持回答各种问题：
        - 学习方法、教育理念
        - 技术问题、编程问题
        - 日常知识、常识问答
        - 创意写作、故事创作
        - 数学题解答
        - 其他任何问题
        """
        messages = [
            {"role": "system", "content": """
你是一位多才多艺的AI助手，擅长回答各种问题：
1. 教育相关：学习方法、教学技巧、教育理念
2. 技术问题：编程、数据分析、软件使用
3. 知识问答：科学、历史、文化、常识
4. 创意内容：写作、故事、诗歌
5. 实用建议：生活技巧、时间管理、健康建议

请用中文回答，保持友好、专业且易于理解。
"""},
            {"role": "user", "content": question}
        ]
        return self._call_api(messages, max_tokens=1000, temperature=0.7)
    
    def _format_dict(self, data: Dict) -> str:
        """将字典格式化为可读文本"""
        return "\n".join([f"- {k}: {v}" for k, v in data.items()])
    
    def _format_list(self, data: list) -> str:
        """将列表格式化为可读文本"""
        return "\n".join([f"- {str(item)}" for item in data])

class OpenAIService(BaseAIService):
    """
    OpenAI API服务实现
    
    使用OpenAI官方API，支持GPT-4、GPT-3.5等模型。
    优点：模型效果好，无需本地资源
    缺点：需要API Key，有使用成本
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.api_key = config.get('api_key', '')  # OpenAI API Key
        self.model_name = config.get('model', 'gpt-4o-mini')  # 默认使用gpt-4o-mini
        
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=self.api_key) if self.api_key else None
            self.available = bool(self.api_key and self.client)
        except ImportError:
            self.client = None
            self.available = False
    
    def _call_api(self, messages: list, max_tokens: int = 500, temperature: float = 0.7) -> str:
        """调用OpenAI API"""
        if not self.client:
            return "OpenAI API未配置"
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"OpenAI调用失败: {str(e)}"
    
    def generate_report(self, analysis_data: Dict[str, Any]) -> str:
        prompt = f"""
基于以下课堂专注度分析数据，生成一份详细的分析报告：

数据概况：
- 平均专注度：{analysis_data.get('avg_engagement', 0):.1%}
- 总监测帧数：{analysis_data.get('total_frames', 0)}
- 监测学生数：{analysis_data.get('student_count', 0)}
- 行为分布：{analysis_data.get('behavior_counts', {})}
- 学生统计：{analysis_data.get('student_summary', [])}

请生成：
1. 课堂整体表现分析
2. 存在的具体问题
3. 针对性改进建议
"""
        messages = [
            {"role": "system", "content": "你是一位专业的教育分析师，擅长分析课堂学生行为数据。用中文回答。"},
            {"role": "user", "content": prompt}
        ]
        return self._call_api(messages, max_tokens=1000)
    
    def query(self, question: str, context: Dict[str, Any]) -> str:
        prompt = f"用户问题：{question}\n\n分析数据：{context}\n\n请用中文回答。"
        messages = [
            {"role": "system", "content": "你是一位专业的教育助手。"},
            {"role": "user", "content": prompt}
        ]
        return self._call_api(messages, max_tokens=500, temperature=0.5)
    
    def get_suggestion(self, current_state: Dict[str, Any]) -> str:
        prompt = f"""
分析当前课堂状态并给出教学建议：
- 学生数：{current_state.get('student_count', 0)}
- 专注度：{current_state.get('engagement', 0):.1%}
- 需要关注：{current_state.get('need_attention', 0)}
- 主要问题：{current_state.get('main_issues', '无')}

请用中文给出简短建议（不超过100字）。
"""
        messages = [
            {"role": "system", "content": "你是一位经验丰富的教师。"},
            {"role": "user", "content": prompt}
        ]
        return self._call_api(messages, max_tokens=150, temperature=0.6)
    
    def general_query(self, question: str) -> str:
        messages = [
            {"role": "system", "content": """
你是一位多才多艺的AI助手，擅长回答各种问题：
1. 教育相关：学习方法、教学技巧、教育理念
2. 技术问题：编程、数据分析、软件使用
3. 知识问答：科学、历史、文化、常识
4. 创意内容：写作、故事、诗歌
5. 实用建议：生活技巧、时间管理、健康建议

请用中文回答，保持友好、专业且易于理解。
"""},
            {"role": "user", "content": question}
        ]
        return self._call_api(messages, max_tokens=1000, temperature=0.7)

class QianWenService(BaseAIService):
    """
    阿里云通义千问API服务实现
    
    使用阿里云提供的通义千问大模型API。
    需要安装依赖：pip install dashscope
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.api_key = config.get('api_key', '')  # 阿里云API Key
        self.model_name = config.get('model', 'qwen-turbo')  # 默认使用qwen-turbo
        
        try:
            from dashscope import Generation
            self.Generation = Generation
            self.available = bool(self.api_key)
            os.environ['DASHSCOPE_API_KEY'] = self.api_key  # 设置环境变量
        except ImportError:
            self.Generation = None
            self.available = False
    
    def _call_api(self, messages: list, max_tokens: int = 500, temperature: float = 0.7) -> str:
        """调用通义千问API"""
        if not self.Generation or not self.api_key:
            return "通义千问API未配置"
        
        try:
            response = self.Generation.call(
                model=self.model_name,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
            if response.status_code == 200:
                return response.output.choices[0].message.content
            return f"API错误: {response.message}"
        except Exception as e:
            return f"通义千问调用失败: {str(e)}"
    
    def generate_report(self, analysis_data: Dict[str, Any]) -> str:
        messages = [
            {"role": "system", "content": "你是一位专业的教育分析师，擅长分析课堂学生行为数据。"},
            {"role": "user", "content": f"""
基于以下课堂专注度分析数据，生成一份详细的分析报告：
- 平均专注度：{analysis_data.get('avg_engagement', 0):.1%}
- 总监测帧数：{analysis_data.get('total_frames', 0)}
- 监测学生数：{analysis_data.get('student_count', 0)}
- 行为分布：{analysis_data.get('behavior_counts', {})}
- 学生统计：{analysis_data.get('student_summary', [])}

请生成课堂整体表现分析、存在问题和改进建议。
"""}
        ]
        return self._call_api(messages, max_tokens=1000)
    
    def query(self, question: str, context: Dict[str, Any]) -> str:
        messages = [
            {"role": "system", "content": "你是一位专业的教育助手。"},
            {"role": "user", "content": f"用户问题：{question}\n\n分析数据：{context}\n\n请用中文回答。"}
        ]
        return self._call_api(messages, max_tokens=500, temperature=0.5)
    
    def get_suggestion(self, current_state: Dict[str, Any]) -> str:
        messages = [
            {"role": "system", "content": "你是一位经验丰富的教师。"},
            {"role": "user", "content": f"""
分析当前课堂状态并给出教学建议：
- 学生数：{current_state.get('student_count', 0)}
- 专注度：{current_state.get('engagement', 0):.1%}
- 需要关注：{current_state.get('need_attention', 0)}

请给出简短建议（不超过100字）。
"""}
        ]
        return self._call_api(messages, max_tokens=150, temperature=0.6)
    
    def general_query(self, question: str) -> str:
        messages = [
            {"role": "system", "content": """
你是一位多才多艺的AI助手，擅长回答各种问题：
1. 教育相关：学习方法、教学技巧、教育理念
2. 技术问题：编程、数据分析、软件使用
3. 知识问答：科学、历史、文化、常识
4. 创意内容：写作、故事、诗歌
5. 实用建议：生活技巧、时间管理、健康建议

请用中文回答，保持友好、专业且易于理解。
"""},
            {"role": "user", "content": question}
        ]
        return self._call_api(messages, max_tokens=1000, temperature=0.7)

class AIProvider:
    """
    AI服务提供者管理器
    
    负责管理所有可用的AI服务，提供服务注册、选择和调用功能。
    
    支持的服务类型：
    - ollama: Ollama本地服务
    - openai: OpenAI API
    - qianwen: 通义千问API
    """
    
    # 支持的服务类型配置
    SUPPORTED_MODELS = {
        'ollama': {
            'name': 'Ollama (本地)',
            'service_class': OllamaService,
            'description': '使用本地Ollama运行的模型（如Qwen、Llama等）',
            'config_fields': [
                {'name': 'model', 'label': '模型名称', 'default': 'qwen2.5:7b', 'required': False},
                {'name': 'base_url', 'label': 'Ollama地址', 'default': 'http://localhost:11434/v1', 'required': False}
            ]
        },
        'openai': {
            'name': 'OpenAI API',
            'service_class': OpenAIService,
            'description': '使用OpenAI官方API（如GPT-4、GPT-3.5）',
            'config_fields': [
                {'name': 'api_key', 'label': 'API Key', 'default': '', 'required': True},
                {'name': 'model', 'label': '模型名称', 'default': 'gpt-4o-mini', 'required': False}
            ]
        },
        'qianwen': {
            'name': '通义千问',
            'service_class': QianWenService,
            'description': '使用阿里云通义千问API',
            'config_fields': [
                {'name': 'api_key', 'label': 'API Key', 'default': '', 'required': True},
                {'name': 'model', 'label': '模型名称', 'default': 'qwen-turbo', 'required': False}
            ]
        }
    }
    
    def __init__(self):
        self.services: Dict[str, BaseAIService] = {}  # 已注册的服务
        self.current_service: Optional[BaseAIService] = None  # 当前选中的服务
        self.current_provider: Optional[str] = None  # 当前服务提供者标识
    
    def register_service(self, provider: str, config: Dict[str, Any]) -> bool:
        """
        注册AI服务
        
        参数：
            provider: 服务提供者标识（ollama/openai/qianwen）
            config: 服务配置字典
        
        返回：
            是否注册成功
        """
        if provider not in self.SUPPORTED_MODELS:
            return False
        
        service_class = self.SUPPORTED_MODELS[provider]['service_class']
        self.services[provider] = service_class(config)
        return True
    
    def select_service(self, provider: str) -> bool:
        """
        选择当前使用的服务
        
        参数：
            provider: 服务提供者标识
        
        返回：
            是否选择成功
        """
        if provider in self.services:
            self.current_service = self.services[provider]
            self.current_provider = provider
            return True
        return False
    
    def is_available(self) -> bool:
        """检查当前服务是否可用"""
        return self.current_service is not None and self.current_service.is_available()
    
    def generate_report(self, analysis_data: Dict[str, Any]) -> str:
        """生成分析报告"""
        if not self.current_service:
            return "未选择AI服务"
        return self.current_service.generate_report(analysis_data)
    
    def query(self, question: str, context: Dict[str, Any]) -> str:
        """自然语言查询"""
        if not self.current_service:
            return "未选择AI服务"
        return self.current_service.query(question, context)
    
    def get_suggestion(self, current_state: Dict[str, Any]) -> str:
        """获取建议"""
        if not self.current_service:
            return "未选择AI服务"
        return self.current_service.get_suggestion(current_state)
    
    def general_query(self, question: str) -> str:
        """
        通用问答（可回答任何问题，不限于监测内容）
        
        参数：
            question: 用户问题
        
        返回：
            回答文本
        """
        if not self.current_service:
            return "未选择AI服务"
        return self.current_service.general_query(question)
    
    def get_provider_info(self, provider: str) -> Optional[Dict[str, Any]]:
        """获取服务提供者信息"""
        return self.SUPPORTED_MODELS.get(provider)
    
    def get_all_providers(self) -> list:
        """获取所有支持的服务提供者列表"""
        return list(self.SUPPORTED_MODELS.keys())
    
    def get_current_status(self) -> Dict[str, Any]:
        """获取当前服务状态"""
        if not self.current_service:
            return {
                'available': False,
                'provider': None,
                'message': '未选择AI服务'
            }
        
        return {
            'available': self.current_service.is_available(),
            'provider': self.current_provider,
            'provider_name': self.SUPPORTED_MODELS.get(self.current_provider, {}).get('name', '未知'),
            'message': '服务已就绪' if self.current_service.is_available() else '服务不可用'
        }

# 创建全局AI提供者实例
ai_provider = AIProvider()

def init_default_services():
    """
    初始化默认服务
    
    注册所有支持的服务，默认选择Ollama服务
    """
    # 注册Ollama服务（默认配置）
    ai_provider.register_service('ollama', {
        'model': 'qwen2.5:7b',
        'base_url': 'http://localhost:11434/v1'
    })
    
    # 默认选择Ollama服务
    ai_provider.select_service('ollama')