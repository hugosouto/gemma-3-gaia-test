"""
OpenAI API client for LLM comparison project.
"""

import os
import time
from typing import Optional
from openai import OpenAI
from models import LLMConfig, LLMResponse


class OpenAIClient:
    """Client for OpenAI API interactions."""
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize OpenAI client.
        
        Args:
            api_key (Optional[str]): OpenAI API key. If None, will try to get from environment.
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenAI API key not provided. Please set OPENAI_API_KEY environment variable or pass api_key parameter."
            )
        
        self.client = OpenAI(api_key=self.api_key)
    
    def generate_response(self, config: LLMConfig, prompt: str) -> LLMResponse:
        """
        Generate response using OpenAI model.
        
        Args:
            config (LLMConfig): Model configuration
            prompt (str): Input prompt
            
        Returns:
            LLMResponse: Model response with metadata
        """
        start_time = time.time()
        
        try:
            # Reason: Using chat completions API as it's the standard for GPT-4 models
            response = self.client.chat.completions.create(
                model=config.model_id,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                max_tokens=config.max_tokens,
                temperature=config.temperature
            )
            
            processing_time = time.time() - start_time
            
            # Extract response text and token count
            response_text = response.choices[0].message.content
            token_count = response.usage.completion_tokens if response.usage else None
            
            return LLMResponse(
                model_name=config.name,
                prompt=prompt,
                response=response_text,
                processing_time=processing_time,
                token_count=token_count
            )
            
        except Exception as e:
            processing_time = time.time() - start_time
            return LLMResponse(
                model_name=config.name,
                prompt=prompt,
                response="",
                processing_time=processing_time,
                error=str(e)
            )
    
    @staticmethod
    def get_available_models() -> list[LLMConfig]:
        """
        Get list of available OpenAI models for comparison.
        
        Returns:
            list[LLMConfig]: List of OpenAI model configurations
        """
        return [
            LLMConfig(
                name="GPT-4o",
                provider="openai",
                model_id="gpt-4o",
                max_tokens=1000,
                temperature=0.7
            ),
            LLMConfig(
                name="GPT-4o-mini",
                provider="openai", 
                model_id="gpt-4o-mini",
                max_tokens=1000,
                temperature=0.7
            )
        ]
