"""LLM服务模块"""

from langchain_openai import ChatOpenAI
from ..config import get_settings

# 全局LLM实例
_llm_instance = None


def get_llm() -> ChatOpenAI:
    """
    获取原生 LangChain LLM 实例(单例模式)
    
    Returns:
        ChatOpenAI 实例
    """
    global _llm_instance
    
    if _llm_instance is None:
        settings = get_settings()
        
        # 优先级: 环境变量 > Settings(llm_*) > Settings(openai_*)
        api_key = (
            os.getenv("LLM_API_KEY") 
            or os.getenv("OPENAI_API_KEY") 
            or settings.llm_api_key 
            or settings.openai_api_key
        )
        base_url = (
            os.getenv("LLM_BASE_URL") 
            or os.getenv("OPENAI_BASE_URL") 
            or settings.llm_base_url 
            or settings.openai_base_url
        )
        model = (
            os.getenv("LLM_MODEL_ID") 
            or os.getenv("OPENAI_MODEL") 
            or settings.llm_model 
            or settings.openai_model
        )
        
        _llm_instance = ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=0.7
        )
        
        print(f"✅ LangChain LLM 服务初始化成功")
        print(f"   模型: {model}")
    
    return _llm_instance


def reset_llm():
    """重置LLM实例(用于测试或重新配置)"""
    global _llm_instance
    _llm_instance = None

