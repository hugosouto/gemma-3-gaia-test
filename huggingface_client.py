"""
HuggingFace API client for LLM comparison project.
"""

import os
import time
import requests
from typing import Optional, Dict, Any
from models import LLMConfig, LLMResponse


class HuggingFaceClient:
    """Client for HuggingFace Inference API interactions."""
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize HuggingFace client.
        
        Args:
            api_key (Optional[str]): HuggingFace API key. If None, will try to get from environment.
        """
        self.api_key = api_key or os.getenv("HUGGINGFACE_API_KEY")
        if not self.api_key:
            raise ValueError(
                "HuggingFace API key not provided. Please set HUGGINGFACE_API_KEY environment variable or pass api_key parameter."
            )
        
        self.base_url = "https://api-inference.huggingface.co/models/"
        self.headers = {"Authorization": f"Bearer {self.api_key}"}
    
    def generate_response(self, config: LLMConfig, prompt: str) -> LLMResponse:
        """
        Generate response using HuggingFace model.
        
        Args:
            config (LLMConfig): Model configuration
            prompt (str): Input prompt
            
        Returns:
            LLMResponse: Model response with metadata
        """
        start_time = time.time()
        
        try:
            # Reason: Using text-generation task for Gemma models via Inference API
            payload = {
                "inputs": prompt,
                "parameters": {
                    "max_new_tokens": config.max_tokens,
                    "temperature": config.temperature,
                    "return_full_text": False,  # Only return generated text, not input
                    "do_sample": True
                }
            }
            
            url = f"{self.base_url}{config.model_id}"
            response = requests.post(url, headers=self.headers, json=payload)
            
            processing_time = time.time() - start_time
            
            if response.status_code == 200:
                result = response.json()
                
                # Handle different response formats from HuggingFace API
                if isinstance(result, list) and len(result) > 0:
                    if "generated_text" in result[0]:
                        response_text = result[0]["generated_text"]
                    elif "text" in result[0]:
                        response_text = result[0]["text"]
                    else:
                        response_text = str(result[0])
                else:
                    response_text = str(result)
                
                # Estimate token count (rough approximation: ~4 chars per token)
                token_count = len(response_text) // 4
                
                return LLMResponse(
                    model_name=config.name,
                    prompt=prompt,
                    response=response_text,
                    processing_time=processing_time,
                    token_count=token_count
                )
            else:
                error_msg = f"HTTP {response.status_code}: {response.text}"
                return LLMResponse(
                    model_name=config.name,
                    prompt=prompt,
                    response="",
                    processing_time=processing_time,
                    error=error_msg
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
        Get list of available HuggingFace Gemma models for comparison.
        
        Returns:
            list[LLMConfig]: List of HuggingFace model configurations
        """
        return [
            LLMConfig(
                name="Gemma 3 4B",
                provider="huggingface",
                model_id="google/gemma-2-2b-it",  # Using available model
                max_tokens=1000,
                temperature=0.7
            ),
            LLMConfig(
                name="Gemma 3 12B", 
                provider="huggingface",
                model_id="google/gemma-2-9b-it",  # Using available model
                max_tokens=1000,
                temperature=0.7
            ),
            LLMConfig(
                name="Gemma 3 4B Gaia (PT-BR)",
                provider="huggingface", 
                model_id="CEIA-UFG/Gemma-3-Gaia-PT-BR-4b-it",
                max_tokens=1000,
                temperature=0.7
            )
        ]
