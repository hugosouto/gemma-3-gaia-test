"""
Main LLM comparison system that orchestrates multiple model clients.
"""

import os
from typing import List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from dotenv import load_dotenv

from models import LLMConfig, LLMResponse, ComparisonResult, ModelStats
from openai_client import OpenAIClient
from huggingface_client import HuggingFaceClient

# Load environment variables
load_dotenv()


class LLMComparison:
    """Main class for comparing responses from multiple LLM models."""
    
    def __init__(self, openai_api_key: Optional[str] = None, huggingface_api_key: Optional[str] = None):
        """
        Initialize LLM comparison system.
        
        Args:
            openai_api_key (Optional[str]): OpenAI API key
            huggingface_api_key (Optional[str]): HuggingFace API key
        """
        self.openai_client = None
        self.huggingface_client = None
        self.model_stats: Dict[str, ModelStats] = {}
        
        # Initialize clients if API keys are available
        try:
            self.openai_client = OpenAIClient(openai_api_key)
        except ValueError as e:
            print(f"OpenAI client not initialized: {e}")
        
        try:
            self.huggingface_client = HuggingFaceClient(huggingface_api_key)
        except ValueError as e:
            print(f"HuggingFace client not initialized: {e}")
    
    def get_all_models(self) -> List[LLMConfig]:
        """
        Get all available models from both providers.
        
        Returns:
            List[LLMConfig]: List of all available model configurations
        """
        models = []
        
        if self.openai_client:
            models.extend(OpenAIClient.get_available_models())
        
        if self.huggingface_client:
            models.extend(HuggingFaceClient.get_available_models())
        
        return models
    
    def compare_models(self, prompt: str, models: Optional[List[LLMConfig]] = None, 
                      parallel: bool = True, timeout: int = 60) -> ComparisonResult:
        """
        Compare responses from multiple models for the same prompt.
        
        Args:
            prompt (str): Input prompt to send to all models
            models (Optional[List[LLMConfig]]): Models to use. If None, uses all available models
            parallel (bool): Whether to run requests in parallel
            timeout (int): Timeout in seconds for each request
            
        Returns:
            ComparisonResult: Comparison results with responses from all models
        """
        if models is None:
            models = self.get_all_models()
        
        if not models:
            raise ValueError("No models available. Please check your API keys.")
        
        responses = []
        
        if parallel:
            responses = self._compare_parallel(prompt, models, timeout)
        else:
            responses = self._compare_sequential(prompt, models)
        
        # Update statistics
        for response in responses:
            if response.model_name not in self.model_stats:
                self.model_stats[response.model_name] = ModelStats(model_name=response.model_name)
            self.model_stats[response.model_name].update_stats(response)
        
        return ComparisonResult(prompt=prompt, responses=responses)
    
    def _compare_parallel(self, prompt: str, models: List[LLMConfig], timeout: int) -> List[LLMResponse]:
        """Run model comparisons in parallel using ThreadPoolExecutor."""
        responses = []
        
        with ThreadPoolExecutor(max_workers=len(models)) as executor:
            # Submit all tasks
            future_to_model = {
                executor.submit(self._generate_single_response, model, prompt): model
                for model in models
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_model, timeout=timeout):
                model = future_to_model[future]
                try:
                    response = future.result(timeout=timeout)
                    responses.append(response)
                except Exception as e:
                    # Create error response for failed requests
                    error_response = LLMResponse(
                        model_name=model.name,
                        prompt=prompt,
                        response="",
                        processing_time=0.0,
                        error=f"Request failed: {str(e)}"
                    )
                    responses.append(error_response)
        
        return responses
    
    def _compare_sequential(self, prompt: str, models: List[LLMConfig]) -> List[LLMResponse]:
        """Run model comparisons sequentially."""
        responses = []
        
        for model in models:
            response = self._generate_single_response(model, prompt)
            responses.append(response)
        
        return responses
    
    def _generate_single_response(self, model: LLMConfig, prompt: str) -> LLMResponse:
        """
        Generate response from a single model.
        
        Args:
            model (LLMConfig): Model configuration
            prompt (str): Input prompt
            
        Returns:
            LLMResponse: Model response
        """
        if model.provider == "openai" and self.openai_client:
            return self.openai_client.generate_response(model, prompt)
        elif model.provider == "huggingface" and self.huggingface_client:
            return self.huggingface_client.generate_response(model, prompt)
        else:
            return LLMResponse(
                model_name=model.name,
                prompt=prompt,
                response="",
                processing_time=0.0,
                error=f"No client available for provider: {model.provider}"
            )
    
    def get_model_statistics(self) -> Dict[str, ModelStats]:
        """
        Get performance statistics for all models.
        
        Returns:
            Dict[str, ModelStats]: Statistics for each model
        """
        return self.model_stats.copy()
    
    def print_comparison_summary(self, result: ComparisonResult) -> None:
        """
        Print a formatted summary of comparison results.
        
        Args:
            result (ComparisonResult): Comparison result to summarize
        """
        print(f"\n{'='*60}")
        print(f"LLM COMPARISON RESULTS")
        print(f"{'='*60}")
        print(f"Prompt: {result.prompt[:100]}{'...' if len(result.prompt) > 100 else ''}")
        print(f"Timestamp: {result.timestamp}")
        print(f"Total Models: {len(result.responses)}")
        print(f"Successful: {len(result.get_successful_responses())}")
        print(f"Failed: {len(result.get_failed_responses())}")
        print(f"{'='*60}")
        
        for response in result.responses:
            print(f"\n🤖 {response.model_name}")
            print(f"⏱️  Processing Time: {response.processing_time:.2f}s")
            
            if response.token_count:
                print(f"🔢 Token Count: {response.token_count}")
            
            if response.error:
                print(f"❌ Error: {response.error}")
            else:
                print(f"✅ Response: {response.response[:200]}{'...' if len(response.response) > 200 else ''}")
            print("-" * 40)
