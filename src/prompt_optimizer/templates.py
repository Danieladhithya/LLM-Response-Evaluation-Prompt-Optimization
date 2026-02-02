"""Prompt template management and library."""

from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
import json
import re


@dataclass
class PromptTemplate:
    """Represents a prompt template with variables."""
    
    name: str
    template: str
    variables: List[str] = field(default_factory=list)
    description: str = ""
    version: str = "1.0"
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Extract variables from template if not provided."""
        if not self.variables:
            self.variables = self._extract_variables()
    
    def _extract_variables(self) -> List[str]:
        """Extract variable names from template."""
        # Find all {variable_name} patterns
        pattern = r'\{(\w+)\}'
        variables = re.findall(pattern, self.template)
        return list(set(variables))
    
    def format(self, **kwargs) -> str:
        """
        Format template with provided variables.
        
        Args:
            **kwargs: Variable values
            
        Returns:
            Formatted prompt string
        """
        # Check if all required variables are provided
        missing = set(self.variables) - set(kwargs.keys())
        if missing:
            raise ValueError(f"Missing required variables: {missing}")
        
        return self.template.format(**kwargs)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "template": self.template,
            "variables": self.variables,
            "description": self.description,
            "version": self.version,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PromptTemplate":
        """Create from dictionary."""
        return cls(**data)


class PromptLibrary:
    """Library for managing prompt templates."""
    
    def __init__(self):
        """Initialize prompt library."""
        self.templates: Dict[str, PromptTemplate] = {}
        self._load_default_templates()
    
    def _load_default_templates(self):
        """Load default prompt templates."""
        # Question answering template
        self.add_template(PromptTemplate(
            name="qa_basic",
            template="Answer the following question: {question}\n\nProvide a clear and concise answer.",
            description="Basic question answering template",
        ))
        
        # Question answering with context
        self.add_template(PromptTemplate(
            name="qa_with_context",
            template="Context: {context}\n\nQuestion: {question}\n\nBased on the context above, provide a detailed answer.",
            description="Question answering with context",
        ))
        
        # Summarization template
        self.add_template(PromptTemplate(
            name="summarization",
            template="Summarize the following text in {length} sentences:\n\n{text}",
            description="Text summarization template",
        ))
        
        # Instruction following
        self.add_template(PromptTemplate(
            name="instruction",
            template="Task: {task}\n\nInstructions: {instructions}\n\nPlease complete the task following the instructions carefully.",
            description="Instruction following template",
        ))
        
        # Chain of thought
        self.add_template(PromptTemplate(
            name="chain_of_thought",
            template="Question: {question}\n\nLet's think step by step:\n1. First, {step1}\n2. Then, {step2}\n3. Finally, {step3}\n\nAnswer:",
            description="Chain of thought reasoning template",
        ))
    
    def add_template(self, template: PromptTemplate) -> None:
        """Add a template to the library."""
        self.templates[template.name] = template
    
    def get_template(self, name: str) -> Optional[PromptTemplate]:
        """Get a template by name."""
        return self.templates.get(name)
    
    def list_templates(self) -> List[str]:
        """List all template names."""
        return list(self.templates.keys())
    
    def remove_template(self, name: str) -> None:
        """Remove a template from the library."""
        if name in self.templates:
            del self.templates[name]
    
    def save_to_file(self, filepath: str) -> None:
        """Save library to JSON file."""
        data = {
            name: template.to_dict()
            for name, template in self.templates.items()
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load_from_file(self, filepath: str) -> None:
        """Load library from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        for name, template_data in data.items():
            template = PromptTemplate.from_dict(template_data)
            self.add_template(template)
    
    def create_variant(
        self,
        base_name: str,
        variant_name: str,
        modifications: Dict[str, str]
    ) -> PromptTemplate:
        """
        Create a variant of an existing template.
        
        Args:
            base_name: Name of base template
            variant_name: Name for the variant
            modifications: Dictionary of modifications to apply
            
        Returns:
            New PromptTemplate variant
        """
        base = self.get_template(base_name)
        if not base:
            raise ValueError(f"Template {base_name} not found")
        
        # Create modified template
        new_template = base.template
        for key, value in modifications.items():
            new_template = new_template.replace(key, value)
        
        variant = PromptTemplate(
            name=variant_name,
            template=new_template,
            description=f"Variant of {base_name}",
            version=base.version,
            metadata={
                "base_template": base_name,
                "modifications": modifications,
            }
        )
        
        self.add_template(variant)
        return variant
