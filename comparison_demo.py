"""
LLM Comparison Demo - Interactive script for comparing multiple LLM responses.
Run this in a Jupyter notebook or as a standalone script.
"""

import os
import json
from typing import List, Optional
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display, HTML, Markdown
import warnings
warnings.filterwarnings('ignore')

from llm_comparison import LLMComparison
from models import LLMConfig

class ComparisonDemo:
    """Interactive demo for LLM comparison."""
    
    def __init__(self):
        """Initialize the comparison demo."""
        print("🚀 Initializing LLM Comparison Demo...")
        self.comparison = LLMComparison()
        self.available_models = self.comparison.get_all_models()
        self.results_history = []
        
        print(f"✅ Found {len(self.available_models)} available models")
        for model in self.available_models:
            print(f"   📝 {model.name} ({model.provider})")
    
    def setup_instructions(self) -> None:
        """Display setup instructions."""
        display(Markdown("""
        # 🔧 Setup Instructions
        
        ## Required API Keys
        Create a `.env` file in this directory with your API keys:
        
        ```
        OPENAI_API_KEY=your_openai_api_key_here
        HUGGINGFACE_API_KEY=your_huggingface_api_key_here
        ```
        
        ## Getting API Keys
        
        ### OpenAI API Key
        1. Go to https://platform.openai.com/api-keys
        2. Create a new secret key
        3. Add it to your `.env` file
        
        ### HuggingFace API Key
        1. Go to https://huggingface.co/settings/tokens
        2. Create a new token with "Read" permissions
        3. Add it to your `.env` file
        
        ## Installation
        ```bash
        pip install -r requirements.txt
        ```
        """))
    
    def compare_prompt(self, prompt: str, selected_models: Optional[List[str]] = None, 
                      parallel: bool = True) -> None:
        """
        Compare a prompt across multiple models and display results.
        
        Args:
            prompt (str): The prompt to send to all models
            selected_models (Optional[List[str]]): Names of models to use. If None, uses all.
            parallel (bool): Whether to run requests in parallel
        """
        print(f"\n🔄 Comparing prompt across models...")
        print(f"Prompt: {prompt[:100]}{'...' if len(prompt) > 100 else ''}")
        
        # Filter models if specific ones are selected
        models_to_use = self.available_models
        if selected_models:
            models_to_use = [m for m in self.available_models if m.name in selected_models]
        
        if not models_to_use:
            print("❌ No valid models selected")
            return
        
        # Run comparison
        result = self.comparison.compare_models(prompt, models_to_use, parallel=parallel)
        self.results_history.append(result)
        
        # Display results
        self._display_comparison_results(result)
        
        return result
    
    def _display_comparison_results(self, result) -> None:
        """Display comparison results in a formatted way."""
        successful_responses = result.get_successful_responses()
        failed_responses = result.get_failed_responses()
        
        # Summary statistics
        display(Markdown(f"""
        ## 📊 Comparison Summary
        - **Total Models**: {len(result.responses)}
        - **Successful**: {len(successful_responses)}
        - **Failed**: {len(failed_responses)}
        - **Average Response Time**: {sum(r.processing_time for r in successful_responses) / len(successful_responses):.2f}s
        """))
        
        # Create DataFrame for successful responses
        if successful_responses:
            response_data = []
            for response in successful_responses:
                response_data.append({
                    'Model': response.model_name,
                    'Response Time (s)': f"{response.processing_time:.2f}",
                    'Token Count': response.token_count or 'N/A',
                    'Response Length': len(response.response),
                    'Response Preview': response.response[:150] + '...' if len(response.response) > 150 else response.response
                })
            
            df = pd.DataFrame(response_data)
            display(HTML("<h3>✅ Successful Responses</h3>"))
            display(df.to_html(index=False, escape=False))
        
        # Show failed responses
        if failed_responses:
            display(HTML("<h3>❌ Failed Responses</h3>"))
            for response in failed_responses:
                display(HTML(f"""
                <div style="border: 1px solid #ff6b6b; padding: 10px; margin: 5px; border-radius: 5px;">
                    <strong>{response.model_name}</strong><br>
                    <em>Error: {response.error}</em>
                </div>
                """))
        
        # Full responses section
        display(HTML("<h3>📝 Full Responses</h3>"))
        for response in successful_responses:
            display(HTML(f"""
            <div style="border: 1px solid #4ecdc4; padding: 15px; margin: 10px 0; border-radius: 8px;">
                <h4 style="color: #2c3e50; margin: 0 0 10px 0;">🤖 {response.model_name}</h4>
                <p style="margin: 5px 0;"><strong>⏱️ Time:</strong> {response.processing_time:.2f}s</p>
                <p style="margin: 5px 0;"><strong>🔢 Tokens:</strong> {response.token_count or 'N/A'}</p>
                <div style="background-color: #f8f9fa; padding: 10px; border-radius: 4px; margin-top: 10px;">
                    <strong>Response:</strong><br>
                    {response.response.replace('\n', '<br>')}
                </div>
            </div>
            """))
    
    def plot_performance_comparison(self) -> None:
        """Create performance comparison plots."""
        if not self.results_history:
            print("No comparison results available. Run some comparisons first!")
            return
        
        # Aggregate data from all results
        model_times = {}
        model_token_counts = {}
        
        for result in self.results_history:
            for response in result.get_successful_responses():
                if response.model_name not in model_times:
                    model_times[response.model_name] = []
                    model_token_counts[response.model_name] = []
                
                model_times[response.model_name].append(response.processing_time)
                if response.token_count:
                    model_token_counts[response.model_name].append(response.token_count)
        
        # Create subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Response time comparison
        models = list(model_times.keys())
        avg_times = [sum(times) / len(times) for times in model_times.values()]
        
        ax1.bar(models, avg_times, color='skyblue')
        ax1.set_title('Average Response Time by Model')
        ax1.set_ylabel('Time (seconds)')
        ax1.tick_params(axis='x', rotation=45)
        
        # Token count comparison (if available)
        if any(model_token_counts.values()):
            token_models = [m for m in models if model_token_counts[m]]
            avg_tokens = [sum(tokens) / len(tokens) for m in token_models 
                         for tokens in [model_token_counts[m]] if tokens]
            
            ax2.bar(token_models, avg_tokens, color='lightgreen')
            ax2.set_title('Average Token Count by Model')
            ax2.set_ylabel('Token Count')
            ax2.tick_params(axis='x', rotation=45)
        else:
            ax2.text(0.5, 0.5, 'No token count data available', 
                    ha='center', va='center', transform=ax2.transAxes)
            ax2.set_title('Token Count Comparison')
        
        plt.tight_layout()
        plt.show()
    
    def export_results(self, filename: str = "llm_comparison_results.json") -> None:
        """Export comparison results to JSON file."""
        if not self.results_history:
            print("No results to export!")
            return
        
        # Convert results to JSON-serializable format
        export_data = []
        for result in self.results_history:
            result_dict = {
                'prompt': result.prompt,
                'timestamp': result.timestamp.isoformat(),
                'responses': []
            }
            
            for response in result.responses:
                response_dict = {
                    'model_name': response.model_name,
                    'prompt': response.prompt,
                    'response': response.response,
                    'timestamp': response.timestamp.isoformat(),
                    'processing_time': response.processing_time,
                    'token_count': response.token_count,
                    'error': response.error
                }
                result_dict['responses'].append(response_dict)
            
            export_data.append(result_dict)
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Results exported to {filename}")

# Demo usage examples
def run_demo():
    """Run interactive demo examples."""
    demo = ComparisonDemo()
    
    # Show setup instructions
    demo.setup_instructions()
    
    # Example prompts
    example_prompts = [
        "Explain quantum computing in simple terms",
        "Write a short story about a robot learning to paint",
        "What are the main challenges in climate change?",
        "Describe the differences between Python and JavaScript"
    ]
    
    print("\n📝 Example usage:")
    print("demo.compare_prompt('Your prompt here')")
    print("demo.plot_performance_comparison()")
    print("demo.export_results()")
    
    return demo

if __name__ == "__main__":
    # Initialize demo
    demo = run_demo()
    
    # Run a sample comparison if API keys are available
    if demo.available_models:
        print("\n🧪 Running sample comparison...")
        demo.compare_prompt("Hello! Please introduce yourself briefly.")
        demo.plot_performance_comparison()