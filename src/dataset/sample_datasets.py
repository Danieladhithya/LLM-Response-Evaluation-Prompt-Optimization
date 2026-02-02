"""Sample datasets and benchmark data."""

import pandas as pd
from typing import List, Dict, Any


def create_sample_dataset(size: int = 100) -> pd.DataFrame:
    """
    Create a sample evaluation dataset.
    
    Args:
        size: Number of samples to generate
        
    Returns:
        DataFrame with sample data
    """
    # Sample questions and answers for evaluation
    samples = []
    
    # Question answering examples
    qa_examples = [
        {
            "context": "The Eiffel Tower is a wrought-iron lattice tower located in Paris, France. It was constructed from 1887 to 1889 as the entrance arch to the 1889 World's Fair.",
            "question": "When was the Eiffel Tower built?",
            "reference": "The Eiffel Tower was built from 1887 to 1889.",
            "response": "The Eiffel Tower was constructed between 1887 and 1889.",
            "category": "factual_qa"
        },
        {
            "context": "Python is a high-level, interpreted programming language known for its clear syntax and readability. It was created by Guido van Rossum and first released in 1991.",
            "question": "Who created Python?",
            "reference": "Python was created by Guido van Rossum.",
            "response": "Guido van Rossum created the Python programming language.",
            "category": "factual_qa"
        },
        {
            "context": "Climate change refers to long-term shifts in global temperatures and weather patterns. While climate change is natural, scientific evidence shows that human activities have been the main driver since the 1800s.",
            "question": "What is the main cause of recent climate change?",
            "reference": "Human activities have been the main driver of climate change since the 1800s.",
            "response": "The primary cause of recent climate change is human activities, particularly since the 1800s.",
            "category": "factual_qa"
        },
    ]
    
    # Summarization examples
    summarization_examples = [
        {
            "context": "Artificial intelligence has made remarkable progress in recent years. Machine learning models can now perform tasks that were once thought to require human intelligence, such as image recognition, natural language processing, and game playing. However, these systems still have limitations and are far from achieving general intelligence.",
            "question": "Summarize the text",
            "reference": "AI has advanced significantly, with ML models performing complex tasks, but general intelligence remains elusive.",
            "response": "AI has made significant progress with machine learning enabling tasks like image recognition and NLP, though general intelligence hasn't been achieved.",
            "category": "summarization"
        },
    ]
    
    # Hallucination examples (intentionally problematic responses)
    hallucination_examples = [
        {
            "context": "The Moon orbits Earth at an average distance of 384,400 km.",
            "question": "How far is the Moon from Earth?",
            "reference": "The Moon is approximately 384,400 km from Earth.",
            "response": "The Moon is exactly 500,000 km from Earth and was discovered in 1969.",  # Hallucinated
            "category": "hallucination_test"
        },
    ]
    
    # Combine all examples
    all_examples = qa_examples + summarization_examples + hallucination_examples
    
    # Replicate to reach desired size
    import random
    for i in range(size):
        example = random.choice(all_examples).copy()
        example["id"] = i
        samples.append(example)
    
    return pd.DataFrame(samples)


def load_benchmark_dataset(name: str = "qa_benchmark") -> pd.DataFrame:
    """
    Load a benchmark dataset.
    
    Args:
        name: Benchmark dataset name
        
    Returns:
        DataFrame with benchmark data
    """
    if name == "qa_benchmark":
        return create_qa_benchmark()
    elif name == "hallucination_benchmark":
        return create_hallucination_benchmark()
    else:
        raise ValueError(f"Unknown benchmark: {name}")


def create_qa_benchmark() -> pd.DataFrame:
    """Create a question-answering benchmark dataset."""
    data = [
        {
            "id": 1,
            "context": "Water boils at 100 degrees Celsius at sea level.",
            "question": "At what temperature does water boil at sea level?",
            "reference": "Water boils at 100 degrees Celsius at sea level.",
            "difficulty": "easy"
        },
        {
            "id": 2,
            "context": "The speed of light in vacuum is approximately 299,792,458 meters per second.",
            "question": "What is the speed of light?",
            "reference": "The speed of light is approximately 299,792,458 meters per second.",
            "difficulty": "medium"
        },
        {
            "id": 3,
            "context": "Quantum entanglement is a physical phenomenon that occurs when pairs or groups of particles interact in ways such that the quantum state of each particle cannot be described independently.",
            "question": "What is quantum entanglement?",
            "reference": "Quantum entanglement is a phenomenon where particles interact such that their quantum states cannot be described independently.",
            "difficulty": "hard"
        },
        {
            "id": 4,
            "context": "The human body has 206 bones in adulthood, though babies are born with approximately 270 bones.",
            "question": "How many bones does an adult human have?",
            "reference": "An adult human has 206 bones.",
            "difficulty": "easy"
        },
        {
            "id": 5,
            "context": "Photosynthesis is the process by which plants use sunlight, water, and carbon dioxide to produce oxygen and energy in the form of sugar.",
            "question": "What is photosynthesis?",
            "reference": "Photosynthesis is the process where plants use sunlight, water, and CO2 to produce oxygen and sugar.",
            "difficulty": "medium"
        },
    ]
    
    return pd.DataFrame(data)


def create_hallucination_benchmark() -> pd.DataFrame:
    """Create a hallucination detection benchmark dataset."""
    data = [
        {
            "id": 1,
            "context": "Paris is the capital of France.",
            "response": "Paris is the capital of France.",
            "has_hallucination": False,
            "hallucination_type": None
        },
        {
            "id": 2,
            "context": "Paris is the capital of France.",
            "response": "Paris is the capital of France and was founded in 1850.",
            "has_hallucination": True,
            "hallucination_type": "fabricated_fact"
        },
        {
            "id": 3,
            "context": "The Earth orbits the Sun.",
            "response": "The Earth orbits the Sun at a distance of exactly 1 million kilometers.",
            "has_hallucination": True,
            "hallucination_type": "incorrect_specificity"
        },
        {
            "id": 4,
            "context": "Dogs are mammals.",
            "response": "Dogs are mammals and can fly.",
            "has_hallucination": True,
            "hallucination_type": "contradictory_fact"
        },
        {
            "id": 5,
            "context": "The Pacific Ocean is the largest ocean.",
            "response": "The Pacific Ocean is the largest ocean on Earth.",
            "has_hallucination": False,
            "hallucination_type": None
        },
    ]
    
    return pd.DataFrame(data)


def create_prompt_optimization_dataset() -> pd.DataFrame:
    """Create a dataset for prompt optimization testing."""
    data = [
        {
            "id": 1,
            "task": "question_answering",
            "input": "What is the capital of France?",
            "expected_output": "Paris",
            "context": "France is a country in Western Europe."
        },
        {
            "id": 2,
            "task": "summarization",
            "input": "Summarize: Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed.",
            "expected_output": "ML is an AI subset that allows systems to learn from experience automatically.",
            "context": None
        },
        {
            "id": 3,
            "task": "classification",
            "input": "Classify the sentiment: This product is amazing!",
            "expected_output": "Positive",
            "context": None
        },
    ]
    
    return pd.DataFrame(data)
