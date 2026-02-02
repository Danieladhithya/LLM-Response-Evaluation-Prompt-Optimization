"""Data processing utilities."""

import re
import pandas as pd
from typing import List, Union


def normalize_whitespace(text: str) -> str:
    """
    Normalize whitespace in text.
    
    Args:
        text: Input text
        
    Returns:
        Text with normalized whitespace
    """
    # Replace multiple spaces with single space
    text = re.sub(r'\s+', ' ', text)
    # Strip leading/trailing whitespace
    return text.strip()


def clean_text(text: str, lowercase: bool = False) -> str:
    """
    Clean text by removing special characters and normalizing.
    
    Args:
        text: Input text
        lowercase: Whether to convert to lowercase
        
    Returns:
        Cleaned text
    """
    # Remove extra whitespace
    text = normalize_whitespace(text)
    
    # Optionally lowercase
    if lowercase:
        text = text.lower()
    
    return text


def preprocess_text(
    text: Union[str, List[str]],
    lowercase: bool = False,
    remove_punctuation: bool = False
) -> Union[str, List[str]]:
    """
    Preprocess text for evaluation.
    
    Args:
        text: Input text or list of texts
        lowercase: Whether to convert to lowercase
        remove_punctuation: Whether to remove punctuation
        
    Returns:
        Preprocessed text
    """
    def process_single(t: str) -> str:
        # Clean text
        t = clean_text(t, lowercase=lowercase)
        
        # Remove punctuation if requested
        if remove_punctuation:
            t = re.sub(r'[^\w\s]', '', t)
            t = normalize_whitespace(t)
        
        return t
    
    if isinstance(text, str):
        return process_single(text)
    else:
        return [process_single(t) for t in text]


def batch_process(
    data: pd.DataFrame,
    column: str,
    func,
    batch_size: int = 100
) -> pd.DataFrame:
    """
    Process DataFrame column in batches.
    
    Args:
        data: Input DataFrame
        column: Column to process
        func: Function to apply
        batch_size: Batch size
        
    Returns:
        DataFrame with processed column
    """
    result = data.copy()
    
    for i in range(0, len(data), batch_size):
        batch = data[column].iloc[i:i+batch_size]
        result[column].iloc[i:i+batch_size] = batch.apply(func)
    
    return result


def extract_keywords(text: str, top_n: int = 10) -> List[str]:
    """
    Extract top keywords from text (simple frequency-based).
    
    Args:
        text: Input text
        top_n: Number of top keywords to return
        
    Returns:
        List of keywords
    """
    # Simple tokenization
    words = re.findall(r'\w+', text.lower())
    
    # Remove common stop words
    stop_words = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'be',
        'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did'
    }
    
    words = [w for w in words if w not in stop_words and len(w) > 2]
    
    # Count frequencies
    from collections import Counter
    word_counts = Counter(words)
    
    # Return top N
    return [word for word, count in word_counts.most_common(top_n)]
