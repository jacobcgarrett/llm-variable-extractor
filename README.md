# LLM Variable Extractor
LLM-based multi-pass variable extraction from freeform text, with features geared toward efficiently turning sets of text samples into coded datasets.

## Features
- Multi-pass extraction pipeline (process text through multiple analytical stages)
- Prompt caching for 90% cost reduction on large datasets
- Parallel processing with thread-safe execution
- Support for OpenAI and Anthropic APIs
- Automatic retry logic and error handling
- CSV input/output with proper sanitization

## Usage
- Edit EXTRACTION_PASSES to define your passes
- Set INPUT_CSV and TEXT_COLUMN
- Configure API provider and model
- Run smoke test first (uncomment at bottom)
- Process full dataset

## Use Cases
- Research: Systematic coding of qualitative data
- Business: Extract insights from customer feedback
- Content analysis: Structure unstructured text at scale

## Development Status
This is an early-stage project extracted from research code, and may change. Documentation and examples will be expanded over time. Contributions and feedback welcome!