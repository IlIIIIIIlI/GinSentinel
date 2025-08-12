"""Enhanced configuration settings for the multi-agent system."""

import os
from pathlib import Path
from typing import Optional, Dict, Any, ClassVar
from pydantic_settings import BaseSettings
from pydantic import Field
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Settings(BaseSettings):
    """Enhanced application settings with intelligent analysis."""
    
    # API Keys
    OPENAI_API_KEY: Optional[str] = Field(None, env='OPENAI_API_KEY')
    ANTHROPIC_API_KEY: Optional[str] = Field(None, env='ANTHROPIC_API_KEY')
    TAVILY_API_KEY: Optional[str] = Field(None, env='TAVILY_API_KEY')
    
    # Model configurations
    DEFAULT_LLM_MODEL: str = Field("gpt-4o", env='DEFAULT_LLM_MODEL')
    ANTHROPIC_MODEL: str = Field("claude-3-5-sonnet-latest", env='ANTHROPIC_MODEL')
    
    # Working directory for file operations
    WORKING_DIRECTORY: Path = Field(Path("./workspace"), env='WORKING_DIRECTORY')
    
    # Agent configurations
    MAX_RECURSION_LIMIT: int = Field(100, env='MAX_RECURSION_LIMIT')
    SEARCH_MAX_RESULTS: int = Field(5, env='SEARCH_MAX_RESULTS')
    
    # Enhanced configurations
    PARALLEL_EXECUTION: bool = Field(True, env='PARALLEL_EXECUTION')
    TIMEOUT_SECONDS: int = Field(300, env='TIMEOUT_SECONDS')
    MAX_RETRIES: int = Field(3, env='MAX_RETRIES')
    LOG_LEVEL: str = Field("INFO", env='LOG_LEVEL')
    ENABLE_METRICS: bool = Field(True, env='ENABLE_METRICS')
    
    # System prompts (ClassVar to avoid Pydantic field issues)
    BASE_SYSTEM_PROMPT: ClassVar[str] = """You are a helpful AI assistant, collaborating with other assistants.
Use the provided tools to progress towards answering the question.
If you are unable to fully answer, that's OK, another assistant will help where you left off.
Execute what you can to make progress.
If you or any of the other assistants have the final answer or deliverable,
prefix your response with FINAL ANSWER so the team knows to stop."""
    
    class Config:
        env_file = '.env'
        env_file_encoding = 'utf-8'
        extra = 'ignore'
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.WORKING_DIRECTORY.mkdir(exist_ok=True, parents=True)
    
    def validate_api_keys(self) -> bool:
        """Validate that required API keys are present."""
        required_keys = []
        if not self.OPENAI_API_KEY:
            required_keys.append("OPENAI_API_KEY")
        if not self.TAVILY_API_KEY:
            required_keys.append("TAVILY_API_KEY")
        
        if required_keys:
            raise ValueError(f"Missing required API keys: {required_keys}")
        return True
    
    def analyze_user_requirements(self, user_request: str) -> Dict[str, bool]:
        """Analyze user request to identify required capabilities."""
        request_lower = user_request.lower()
        
        return {
            'research_needed': any(keyword in request_lower for keyword in [
                'search', 'find', 'research', 'information', 'web', 'look up', 'investigate',
                'how to', 'show me', 'explain'
            ]),
            'charts_needed': any(keyword in request_lower for keyword in [
                'chart', 'graph', 'plot', 'visualiz', 'diagram', 'figure', 'visual'
            ]),
            'writing_needed': any(keyword in request_lower for keyword in [
                'write', 'report', 'document', 'summary', 'article', 'content', 'guide'
            ]),
            'code_needed': any(keyword in request_lower for keyword in [
                'code', 'program', 'script', 'python', 'implement', 'algorithm'
            ]),
            'file_processing_needed': any(keyword in request_lower for keyword in [
                'save', 'file', 'export', 'download', 'store'
            ])
        }


# Global settings instance
settings = Settings()

# Ensure working directory exists
settings.WORKING_DIRECTORY.mkdir(exist_ok=True, parents=True)