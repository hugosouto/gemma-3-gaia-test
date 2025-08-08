"""
Data models for LLM comparison project using pydantic.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from datetime import datetime


class LLMConfig(BaseModel):
    """Configuration for an LLM model."""
    
    name: str = Field(..., description="Display name of the model")
    provider: str = Field(..., description="Provider (openai or huggingface)")
    model_id: str = Field(..., description="Model identifier")
    max_tokens: int = Field(default=1000, description="Maximum tokens in response")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="Temperature for generation")


class LLMResponse(BaseModel):
    """Response from an LLM model."""
    
    model_name: str = Field(..., description="Name of the model that generated the response")
    prompt: str = Field(..., description="Input prompt sent to the model")
    response: str = Field(..., description="Generated response text")
    timestamp: datetime = Field(default_factory=datetime.now, description="When the response was generated")
    processing_time: float = Field(..., description="Time taken to generate response in seconds")
    token_count: Optional[int] = Field(None, description="Number of tokens in the response")
    error: Optional[str] = Field(None, description="Error message if generation failed")


class ComparisonResult(BaseModel):
    """Results from comparing multiple LLM responses."""
    
    prompt: str = Field(..., description="Input prompt used for all models")
    responses: List[LLMResponse] = Field(..., description="List of responses from different models")
    timestamp: datetime = Field(default_factory=datetime.now, description="When the comparison was performed")
    
    def get_successful_responses(self) -> List[LLMResponse]:
        """Get only successful responses (no errors)."""
        return [response for response in self.responses if response.error is None]
    
    def get_failed_responses(self) -> List[LLMResponse]:
        """Get only failed responses (with errors)."""
        return [response for response in self.responses if response.error is not None]


class ModelStats(BaseModel):
    """Statistics for a model's performance."""
    
    model_name: str = Field(..., description="Name of the model")
    total_requests: int = Field(default=0, description="Total number of requests made")
    successful_requests: int = Field(default=0, description="Number of successful requests")
    failed_requests: int = Field(default=0, description="Number of failed requests")
    average_response_time: float = Field(default=0.0, description="Average response time in seconds")
    average_token_count: Optional[float] = Field(None, description="Average tokens per response")
    
    def update_stats(self, response: LLMResponse) -> None:
        """Update statistics with a new response."""
        self.total_requests += 1
        
        if response.error is None:
            self.successful_requests += 1
            # Update average response time
            self.average_response_time = (
                (self.average_response_time * (self.successful_requests - 1) + response.processing_time)
                / self.successful_requests
            )
            
            # Update average token count if available
            if response.token_count and self.average_token_count is not None:
                self.average_token_count = (
                    (self.average_token_count * (self.successful_requests - 1) + response.token_count)
                    / self.successful_requests
                )
            elif response.token_count:
                self.average_token_count = float(response.token_count)
        else:
            self.failed_requests += 1
