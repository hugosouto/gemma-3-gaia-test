# LLM Comparison Notebook

A comprehensive tool for comparing responses from multiple Large Language Models (LLMs) including OpenAI GPT models and HuggingFace Gemma models.

## 🎯 Features

- **Multi-Provider Support**: Compare models from OpenAI and HuggingFace
- **Parallel Processing**: Run model requests simultaneously for faster comparisons
- **Interactive Visualization**: Beautiful HTML displays and performance charts
- **Performance Tracking**: Monitor response times, token counts, and success rates
- **Export Capabilities**: Save results to JSON for further analysis
- **Robust Error Handling**: Graceful handling of API failures and timeouts
- **Type Safety**: Full type hints and pydantic validation

## 🔧 Models Supported

### OpenAI Models
- **GPT-4o**: Latest GPT-4 optimized model
- **GPT-4o-mini**: Smaller, faster variant of GPT-4o

### HuggingFace Models  
- **Gemma 3 4B**: Google's Gemma 2B instruction-tuned model
- **Gemma 3 12B**: Google's Gemma 9B instruction-tuned model
- **Gemma 3 4B Gaia (PT-BR)**: CEIA-UFG's Portuguese-tuned Gemma model

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd gemma-3-gaia-test

# Create a virtual environment (recommended)
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. API Keys Setup

Copy the example environment file and add your API keys:

```bash
cp .env.example .env
```

Edit `.env` with your actual API keys:

```env
OPENAI_API_KEY=your_openai_api_key_here
HUGGINGFACE_API_KEY=your_huggingface_api_key_here
```

#### Getting API Keys

**OpenAI API Key:**
1. Visit [OpenAI API Keys](https://platform.openai.com/api-keys)
2. Create a new secret key
3. Add to your `.env` file

**HuggingFace API Key:**
1. Visit [HuggingFace Tokens](https://huggingface.co/settings/tokens)
2. Create a new token with "Read" permissions
3. Add to your `.env` file

### 3. Usage

#### Interactive Demo (Recommended)

```python
from comparison_demo import ComparisonDemo

# Initialize the demo
demo = ComparisonDemo()

# Compare a prompt across all available models
result = demo.compare_prompt("Explain quantum computing in simple terms")

# Create performance visualizations
demo.plot_performance_comparison()

# Export results
demo.export_results("my_comparison_results.json")
```

#### Direct API Usage

```python
from llm_comparison import LLMComparison

# Initialize comparison system
comparison = LLMComparison()

# Run comparison
result = comparison.compare_models("Your prompt here")

# Print formatted results
comparison.print_comparison_summary(result)

# Get performance statistics
stats = comparison.get_model_statistics()
for model_name, model_stats in stats.items():
    print(f"{model_name}: {model_stats.average_response_time:.2f}s avg")
```

#### Jupyter Notebook Usage

```python
# In a Jupyter cell
from comparison_demo import run_demo

# Initialize and display setup instructions
demo = run_demo()

# Use the demo interactively
demo.compare_prompt("Write a haiku about artificial intelligence")
```

## 📊 Example Output

When you run a comparison, you'll see:

- **Summary statistics** (total models, success rate, average response time)
- **Tabular comparison** of key metrics
- **Full responses** from each model with formatting
- **Error handling** for failed requests
- **Performance charts** comparing response times and token counts

## 🧪 Testing

Run the test suite:

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=. --cov-report=html

# Run specific test file
pytest tests/test_models.py -v
```

## 📁 Project Structure

```
gemma-3-gaia-test/
├── models.py                  # Pydantic data models
├── openai_client.py          # OpenAI API client
├── huggingface_client.py     # HuggingFace API client
├── llm_comparison.py         # Main comparison orchestrator
├── comparison_demo.py        # Interactive demo interface
├── requirements.txt          # Python dependencies
├── .env.example             # Environment template
├── PLANNING.md              # Project planning and goals
├── TASK.md                  # Task tracking
├── README.md                # This file
└── tests/                   # Unit tests
    ├── __init__.py
    └── test_models.py
```

## ⚙️ Configuration

### Model Configuration

Models can be customized with different parameters:

```python
from models import LLMConfig

custom_config = LLMConfig(
    name="Custom GPT-4",
    provider="openai",
    model_id="gpt-4o",
    max_tokens=1500,
    temperature=0.5
)
```

### Parallel vs Sequential Processing

```python
# Parallel processing (default, faster)
result = comparison.compare_models(prompt, parallel=True)

# Sequential processing (slower but more predictable)
result = comparison.compare_models(prompt, parallel=False)
```

## 🛠️ Advanced Features

### Custom Model Selection

```python
# Compare only specific models
selected_models = ["GPT-4o", "Gemma 3 4B Gaia (PT-BR)"]
demo.compare_prompt("Olá, como você está?", selected_models=selected_models)
```

### Timeout Configuration

```python
# Set custom timeout (default: 60 seconds)
result = comparison.compare_models(prompt, timeout=30)
```

### Performance Monitoring

```python
# Get detailed statistics
stats = comparison.get_model_statistics()
for model_name, model_stats in stats.items():
    print(f"""
    Model: {model_name}
    Success Rate: {model_stats.successful_requests / model_stats.total_requests * 100:.1f}%
    Avg Response Time: {model_stats.average_response_time:.2f}s
    Avg Tokens: {model_stats.average_token_count or 'N/A'}
    """)
```

## 🔍 Troubleshooting

### Common Issues

1. **API Key Errors**: Ensure your `.env` file is in the project root with valid API keys
2. **Module Not Found**: Make sure you've installed all requirements: `pip install -r requirements.txt`
3. **Model Unavailable**: Some HuggingFace models may be temporarily unavailable
4. **Rate Limits**: OpenAI and HuggingFace have rate limits; reduce parallel requests if needed

### Debug Mode

For debugging, you can run individual components:

```python
# Test OpenAI client directly
from openai_client import OpenAIClient
client = OpenAIClient()
models = client.get_available_models()

# Test HuggingFace client directly  
from huggingface_client import HuggingFaceClient
hf_client = HuggingFaceClient()
hf_models = hf_client.get_available_models()
```

## 🤝 Contributing

1. Follow PEP8 style guidelines
2. Add type hints to all functions
3. Write docstrings using Google style
4. Add unit tests for new features
5. Keep files under 500 lines

## 📝 License

This project is open source. Please check the specific license file for details.

## 🎉 Acknowledgments

- OpenAI for providing GPT models
- HuggingFace for the Transformers library and model hosting
- Google for the Gemma model family
- CEIA-UFG for the Portuguese-tuned Gemma model
