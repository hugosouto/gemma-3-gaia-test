"""
Unit tests for pydantic models in the LLM comparison project.
"""

import pytest
from datetime import datetime
from models import LLMConfig, LLMResponse, ComparisonResult, ModelStats


class TestLLMConfig:
    """Tests for LLMConfig model."""
    
    def test_llm_config_creation(self):
        """Test creating a valid LLMConfig."""
        config = LLMConfig(
            name="Test Model",
            provider="openai",
            model_id="gpt-4",
            max_tokens=500,
            temperature=0.5
        )
        
        assert config.name == "Test Model"
        assert config.provider == "openai"
        assert config.model_id == "gpt-4"
        assert config.max_tokens == 500
        assert config.temperature == 0.5
    
    def test_llm_config_defaults(self):
        """Test LLMConfig with default values."""
        config = LLMConfig(
            name="Test Model",
            provider="openai",
            model_id="gpt-4"
        )
        
        assert config.max_tokens == 1000  # Default value
        assert config.temperature == 0.7  # Default value
    
    def test_temperature_validation(self):
        """Test temperature validation bounds."""
        # Valid temperature
        config = LLMConfig(name="Test", provider="openai", model_id="gpt-4", temperature=1.0)
        assert config.temperature == 1.0
        
        # Invalid temperature should raise validation error
        with pytest.raises(ValueError):
            LLMConfig(name="Test", provider="openai", model_id="gpt-4", temperature=-0.1)
        
        with pytest.raises(ValueError):
            LLMConfig(name="Test", provider="openai", model_id="gpt-4", temperature=2.1)


class TestLLMResponse:
    """Tests for LLMResponse model."""
    
    def test_successful_response(self):
        """Test creating a successful LLMResponse."""
        response = LLMResponse(
            model_name="GPT-4",
            prompt="Test prompt",
            response="Test response",
            processing_time=1.5,
            token_count=50
        )
        
        assert response.model_name == "GPT-4"
        assert response.prompt == "Test prompt"
        assert response.response == "Test response"
        assert response.processing_time == 1.5
        assert response.token_count == 50
        assert response.error is None
        assert isinstance(response.timestamp, datetime)
    
    def test_error_response(self):
        """Test creating an error LLMResponse."""
        response = LLMResponse(
            model_name="GPT-4",
            prompt="Test prompt",
            response="",
            processing_time=0.5,
            error="API key invalid"
        )
        
        assert response.error == "API key invalid"
        assert response.response == ""


class TestComparisonResult:
    """Tests for ComparisonResult model."""
    
    def test_comparison_result_creation(self):
        """Test creating a ComparisonResult."""
        responses = [
            LLMResponse(
                model_name="Model1",
                prompt="Test",
                response="Response1",
                processing_time=1.0
            ),
            LLMResponse(
                model_name="Model2",
                prompt="Test",
                response="Response2",
                processing_time=2.0
            )
        ]
        
        result = ComparisonResult(
            prompt="Test prompt",
            responses=responses
        )
        
        assert result.prompt == "Test prompt"
        assert len(result.responses) == 2
        assert isinstance(result.timestamp, datetime)
    
    def test_get_successful_responses(self):
        """Test filtering successful responses."""
        responses = [
            LLMResponse(model_name="Model1", prompt="Test", response="OK", processing_time=1.0),
            LLMResponse(model_name="Model2", prompt="Test", response="", processing_time=0.5, error="Failed"),
            LLMResponse(model_name="Model3", prompt="Test", response="Also OK", processing_time=1.5)
        ]
        
        result = ComparisonResult(prompt="Test", responses=responses)
        successful = result.get_successful_responses()
        
        assert len(successful) == 2
        assert all(r.error is None for r in successful)
    
    def test_get_failed_responses(self):
        """Test filtering failed responses."""
        responses = [
            LLMResponse(model_name="Model1", prompt="Test", response="OK", processing_time=1.0),
            LLMResponse(model_name="Model2", prompt="Test", response="", processing_time=0.5, error="Failed")
        ]
        
        result = ComparisonResult(prompt="Test", responses=responses)
        failed = result.get_failed_responses()
        
        assert len(failed) == 1
        assert failed[0].error == "Failed"


class TestModelStats:
    """Tests for ModelStats model."""
    
    def test_model_stats_initialization(self):
        """Test ModelStats initialization."""
        stats = ModelStats(model_name="GPT-4")
        
        assert stats.model_name == "GPT-4"
        assert stats.total_requests == 0
        assert stats.successful_requests == 0
        assert stats.failed_requests == 0
        assert stats.average_response_time == 0.0
        assert stats.average_token_count is None
    
    def test_update_stats_success(self):
        """Test updating stats with successful response."""
        stats = ModelStats(model_name="GPT-4")
        response = LLMResponse(
            model_name="GPT-4",
            prompt="Test",
            response="Success",
            processing_time=2.0,
            token_count=100
        )
        
        stats.update_stats(response)
        
        assert stats.total_requests == 1
        assert stats.successful_requests == 1
        assert stats.failed_requests == 0
        assert stats.average_response_time == 2.0
        assert stats.average_token_count == 100.0
    
    def test_update_stats_failure(self):
        """Test updating stats with failed response."""
        stats = ModelStats(model_name="GPT-4")
        response = LLMResponse(
            model_name="GPT-4",
            prompt="Test",
            response="",
            processing_time=0.5,
            error="Failed"
        )
        
        stats.update_stats(response)
        
        assert stats.total_requests == 1
        assert stats.successful_requests == 0
        assert stats.failed_requests == 1
    
    def test_update_stats_multiple_responses(self):
        """Test updating stats with multiple responses."""
        stats = ModelStats(model_name="GPT-4")
        
        # First successful response
        response1 = LLMResponse(
            model_name="GPT-4",
            prompt="Test1",
            response="Success1",
            processing_time=1.0,
            token_count=50
        )
        stats.update_stats(response1)
        
        # Second successful response  
        response2 = LLMResponse(
            model_name="GPT-4",
            prompt="Test2",
            response="Success2",
            processing_time=3.0,
            token_count=150
        )
        stats.update_stats(response2)
        
        assert stats.total_requests == 2
        assert stats.successful_requests == 2
        assert stats.average_response_time == 2.0  # (1.0 + 3.0) / 2
        assert stats.average_token_count == 100.0  # (50 + 150) / 2