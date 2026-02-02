# Contributing to LLM Evaluation Framework

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/yourusername/llm-evaluation-framework.git`
3. Create a virtual environment: `python -m venv venv`
4. Install dependencies: `pip install -r requirements.txt`
5. Install dev dependencies: `pip install -e ".[dev]"`

## Development Workflow

1. Create a feature branch: `git checkout -b feature/your-feature-name`
2. Make your changes
3. Run tests: `pytest tests/`
4. Format code: `black src/ tests/`
5. Check linting: `flake8 src/ tests/`
6. Commit changes: `git commit -m "Description of changes"`
7. Push to your fork: `git push origin feature/your-feature-name`
8. Create a Pull Request

## Code Style

- Follow PEP 8 guidelines
- Use Black for code formatting (line length: 100)
- Add type hints where appropriate
- Write docstrings for all public functions and classes
- Keep functions focused and modular

## Testing

- Write tests for new features
- Maintain test coverage above 80%
- Use pytest for testing
- Place tests in the `tests/` directory

## Pull Request Guidelines

- Provide a clear description of changes
- Reference related issues
- Include tests for new features
- Update documentation as needed
- Ensure all tests pass
- Keep PRs focused on a single feature/fix

## Reporting Issues

- Use GitHub Issues
- Provide a clear description
- Include steps to reproduce
- Add relevant code snippets or error messages
- Specify your environment (Python version, OS, etc.)

## Questions?

Feel free to open an issue for questions or discussions.
