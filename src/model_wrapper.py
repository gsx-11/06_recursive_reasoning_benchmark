"""
Model Wrapper for Local LLM Inference

Supports:
- Ollama (phi3, gemma2, mistral)
- Quantized models (Q4, Q8)
- Batch inference
- Token counting
"""

import requests
import json
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import logging
import time

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuration for a language model."""
    name: str
    display_name: str
    params: float
    quantization: str
    context_length: int
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 1024


class OllamaModel:
    """
    Wrapper for Ollama models.
    
    Provides a unified interface for inference with local models.
    """
    
    def __init__(
        self,
        model_name: str,
        base_url: str = "http://localhost:11434",
        config: Optional[ModelConfig] = None
    ):
        """
        Initialize Ollama model.
        
        Args:
            model_name: Name of Ollama model (e.g., "phi3:mini")
            base_url: Ollama server URL
            config: Optional model configuration
        """
        self.name = model_name
        self.base_url = base_url
        self.config = config
        
        # Check if model is available
        if not self._check_model_available():
            logger.warning(f"Model {model_name} not found. You may need to pull it with: ollama pull {model_name}")
    
    def _check_model_available(self) -> bool:
        """Check if model is available in Ollama."""
        try:
            response = requests.get(f"{self.base_url}/api/tags")
            if response.status_code == 200:
                models = response.json().get('models', [])
                return any(m['name'] == self.name for m in models)
        except Exception as e:
            logger.error(f"Error checking model availability: {e}")
        return False
    
    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[List[str]] = None
    ) -> str:
        """
        Generate text completion.
        
        Args:
            prompt: Input prompt
            temperature: Sampling temperature (overrides config)
            max_tokens: Maximum tokens to generate
            stop: Stop sequences
            
        Returns:
            Generated text
        """
        temp = temperature if temperature is not None else (
            self.config.temperature if self.config else 0.7
        )
        max_tok = max_tokens if max_tokens is not None else (
            self.config.max_tokens if self.config else 1024
        )
        
        payload = {
            "model": self.name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temp,
                "num_predict": max_tok,
            }
        }
        
        if stop:
            payload["options"]["stop"] = stop
        
        try:
            start_time = time.time()
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=120  # 2 minute timeout
            )
            elapsed = time.time() - start_time
            
            response.raise_for_status()
            result = response.json()
            
            generated_text = result.get('response', '')
            
            logger.debug(f"Generated {len(generated_text.split())} tokens in {elapsed:.2f}s")
            
            return generated_text
            
        except requests.exceptions.Timeout:
            logger.error("Request timeout")
            return ""
        except Exception as e:
            logger.error(f"Error generating text: {e}")
            return ""
    
    def generate_chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> str:
        """
        Generate using chat format.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            
        Returns:
            Generated response
        """
        temp = temperature if temperature is not None else (
            self.config.temperature if self.config else 0.7
        )
        max_tok = max_tokens if max_tokens is not None else (
            self.config.max_tokens if self.config else 1024
        )
        
        payload = {
            "model": self.name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temp,
                "num_predict": max_tok,
            }
        }
        
        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=120
            )
            
            response.raise_for_status()
            result = response.json()
            
            return result.get('message', {}).get('content', '')
            
        except Exception as e:
            logger.error(f"Error in chat generation: {e}")
            return ""
    
    def count_tokens(self, text: str) -> int:
        """
        Approximate token count.
        
        For production, use actual tokenizer.
        """
        # Simple approximation: ~4 chars per token
        return len(text) // 4
    
    def get_info(self) -> Dict[str, Any]:
        """Get model information."""
        try:
            response = requests.post(
                f"{self.base_url}/api/show",
                json={"name": self.name}
            )
            
            if response.status_code == 200:
                return response.json()
        except Exception as e:
            logger.error(f"Error getting model info: {e}")
        
        return {}


class ModelFactory:
    """Factory for creating model instances."""
    
    @staticmethod
    def create(
        model_name: str,
        config: Dict[str, Any],
        ollama_host: Optional[str] = None
    ) -> OllamaModel:
        """
        Create model instance from config.
        
        Args:
            model_name: Name of model ('phi3', 'gemma2', 'mistral')
            config: Configuration dictionary
            ollama_host: Optional Ollama server URL
            
        Returns:
            OllamaModel instance
        """
        models_config = config.get('models', {})
        model_config_dict = models_config.get(model_name, {})
        
        # Create ModelConfig
        model_config = ModelConfig(
            name=model_config_dict.get('name', f'{model_name}:latest'),
            display_name=model_config_dict.get('display_name', model_name),
            params=model_config_dict.get('params', 1e9),
            quantization=model_config_dict.get('quantization', 'q4_K_M'),
            context_length=model_config_dict.get('context_length', 4096),
            temperature=model_config_dict.get('temperature', 0.7)
        )
        
        # Get Ollama host
        if ollama_host is None:
            docker_config = config.get('docker', {})
            ollama_host = docker_config.get('ollama_host', 'http://localhost:11434')
        
        return OllamaModel(
            model_name=model_config.name,
            base_url=ollama_host,
            config=model_config
        )
    
    @staticmethod
    def create_all(
        config: Dict[str, Any],
        ollama_host: Optional[str] = None
    ) -> Dict[str, OllamaModel]:
        """
        Create all configured models.
        
        Args:
            config: Configuration dictionary
            ollama_host: Optional Ollama server URL
            
        Returns:
            Dictionary of model_name -> OllamaModel
        """
        models = {}
        models_config = config.get('models', {})
        
        for model_name in models_config.keys():
            try:
                model = ModelFactory.create(model_name, config, ollama_host)
                models[model_name] = model
                logger.info(f"✓ Loaded model: {model_name}")
            except Exception as e:
                logger.error(f"✗ Failed to load model {model_name}: {e}")
        
        return models


# Example usage
if __name__ == "__main__":
    import yaml
    
    # Load config
    with open("config/settings.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    # Create model
    model = ModelFactory.create("phi3", config)
    
    # Test generation
    prompt = "Solve this problem: What is 2 + 2?"
    response = model.generate(prompt)
    print(f"Response: {response}")


