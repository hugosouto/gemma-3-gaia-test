# LLM Comparison Notebook Plan

## Notes
- User requests a notebook to compare responses from multiple LLMs: OpenAI 4o, OpenAI 4o-mini, Google Gemma 3 4B, Gemma 3 12B, and Gemma 3 4B Gaia (https://huggingface.co/CEIA-UFG/Gemma-3-Gaia-PT-BR-4b-it).
- The comparison should use the same input text for all models.
- The task involves integrating with OpenAI and HuggingFace APIs.
- Project rules: use clear modular code, Pytest tests, PEP8, pydantic, FastAPI if needed, and do not install packages in base conda env.

## Task List
- [ ] Design notebook structure for LLM response comparison
- [ ] Set up API access for OpenAI and HuggingFace models
- [ ] Implement code to send prompt to each model and collect responses
- [ ] Display and compare responses in the notebook
- [ ] Add at least minimal tests for any helper functions

## Current Goal
Review project docs and add task to TASK.md