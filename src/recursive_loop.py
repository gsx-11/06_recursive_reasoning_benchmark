"""
Recursive Reasoning Loop Implementation

Based on "Less is More: Recursive Reasoning with Tiny Networks" (2025)
Implements multi-step recursive reasoning with self-critique and refinement.
Integrates with Adaptive Controller for dynamic stopping.
"""

import time
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
import logging

from .adaptive_controller import (
    AdaptiveRecursionController,
    ControllerConfig,
    create_controller
)

logger = logging.getLogger(__name__)


@dataclass
class ReasoningStep:
    """Single step in the recursive reasoning process."""
    step: int
    answer: str
    critique: Optional[str] = None
    confidence: float = 0.0
    tokens_used: int = 0
    time_ms: float = 0.0
    
    
@dataclass
class ReasoningTrace:
    """Complete trace of recursive reasoning process."""
    task_id: str
    model_name: str
    depth: int
    steps: List[ReasoningStep] = field(default_factory=list)
    final_answer: str = ""
    converged: bool = False
    convergence_step: Optional[int] = None
    total_tokens: int = 0
    total_time_ms: float = 0.0
    
    def add_step(self, step: ReasoningStep):
        """Add a reasoning step to the trace."""
        self.steps.append(step)
        self.total_tokens += step.tokens_used
        self.total_time_ms += step.time_ms


class RecursiveReasoner:
    """
    Implements recursive self-reflection reasoning loop.
    
    The model:
    1. Generates an initial answer
    2. Critiques its own answer
    3. Refines the answer based on critique
    4. Repeats for `depth` iterations
    
    Inspired by TRM's approach:
    - Answer y is recursively improved
    - Latent reasoning z guides improvements
    - Deep supervision across multiple steps
    """
    
    def __init__(
        self,
        model,
        critique_prompt: str,
        refinement_prompt: str,
        early_stop: bool = True,
        convergence_threshold: float = 0.95,
        max_nsup: int = 16,
        adaptive_controller: Optional[AdaptiveRecursionController] = None
    ):
        """
        Initialize recursive reasoner.
        
        Args:
            model: Language model instance with generate() method
            critique_prompt: Template for self-critique
            refinement_prompt: Template for answer refinement
            early_stop: Whether to stop early on convergence
            convergence_threshold: Similarity threshold for early stopping
            max_nsup: Maximum supervision steps (from paper: Nsup=16)
            adaptive_controller: Optional adaptive controller for dynamic stopping
        """
        self.model = model
        self.critique_prompt = critique_prompt
        self.refinement_prompt = refinement_prompt
        self.early_stop = early_stop
        self.convergence_threshold = convergence_threshold
        self.max_nsup = max_nsup
        self.controller = adaptive_controller
        
    def recursive_reasoning(
        self,
        task: str,
        depth: int = 3,
        task_id: str = "unknown",
        verbose: bool = False
    ) -> ReasoningTrace:
        """
        Perform multi-step recursive reasoning.
        
        Args:
            task: Input task/question
            depth: Number of recursive refinement steps
            task_id: Unique identifier for the task
            verbose: Whether to print progress
            
        Returns:
            ReasoningTrace with full history of reasoning steps
        """
        trace = ReasoningTrace(
            task_id=task_id,
            model_name=self.model.name if hasattr(self.model, 'name') else 'unknown',
            depth=depth
        )
        
        # Step 0: Initial answer
        if verbose:
            logger.info(f"[Task {task_id}] Generating initial answer...")
            
        start_time = time.time()
        initial_answer = self.model.generate(task)
        elapsed_ms = (time.time() - start_time) * 1000
        
        initial_step = ReasoningStep(
            step=0,
            answer=initial_answer,
            tokens_used=self._count_tokens(initial_answer),
            time_ms=elapsed_ms
        )
        trace.add_step(initial_step)
        
        current_answer = initial_answer
        previous_loss = 1.0  # Initialize with high loss
        
        # Reset controller for new task
        if self.controller:
            self.controller.reset()
        
        # Recursive refinement loop (depth steps)
        for d in range(1, depth + 1):
            if verbose:
                logger.info(f"[Task {task_id}] Recursion step {d}/{depth}")
                
            # Self-critique
            critique_start = time.time()
            critique_query = self._format_critique(current_answer)
            critique = self.model.generate(critique_query)
            critique_time = (time.time() - critique_start) * 1000
            
            # Refine answer
            refine_start = time.time()
            refine_query = self._format_refinement(current_answer, critique)
            refined_answer = self.model.generate(refine_query)
            refine_time = (time.time() - refine_start) * 1000
            
            total_step_time = critique_time + refine_time
            total_step_tokens = (
                self._count_tokens(critique) + 
                self._count_tokens(refined_answer)
            )
            
            step = ReasoningStep(
                step=d,
                answer=refined_answer,
                critique=critique,
                tokens_used=total_step_tokens,
                time_ms=total_step_time
            )
            trace.add_step(step)
            
            # Compute approximate loss (1 - similarity as proxy)
            answer_changed = (current_answer != refined_answer)
            similarity = self._answer_similarity(current_answer, refined_answer)
            current_loss = 1.0 - similarity
            
            # Adaptive controller decision
            if self.controller:
                should_continue, halt_reason = self.controller.should_continue(
                    step=d,
                    current_loss=current_loss,
                    previous_loss=previous_loss if d > 1 else None,
                    answer_changed=answer_changed
                )
                
                if not should_continue:
                    trace.converged = True
                    trace.convergence_step = d
                    if verbose:
                        logger.info(f"[Task {task_id}] Controller halted at step {d}: {halt_reason}")
                    break
            
            # Fallback: Check for convergence (early stopping)
            elif self.early_stop and d > 1:
                if similarity >= self.convergence_threshold:
                    trace.converged = True
                    trace.convergence_step = d
                    if verbose:
                        logger.info(f"[Task {task_id}] Converged at step {d} (similarity: {similarity:.3f})")
                    break
                    
            current_answer = refined_answer
            previous_loss = current_loss
            
        trace.final_answer = current_answer
        return trace
    
    def deep_supervision_reasoning(
        self,
        task: str,
        n_recursions: int = 6,
        nsup: int = 16,
        task_id: str = "unknown",
        verbose: bool = False
    ) -> ReasoningTrace:
        """
        Implement deep supervision approach from TRM paper.
        
        Performs nsup supervision steps, each with n latent recursions.
        Carries latent features (y, z) across supervision steps.
        
        Args:
            task: Input task
            n_recursions: Number of latent recursions per supervision step
            nsup: Number of supervision steps (max 16 from paper)
            task_id: Task identifier
            verbose: Print progress
            
        Returns:
            ReasoningTrace with supervision steps
        """
        trace = ReasoningTrace(
            task_id=task_id,
            model_name=self.model.name if hasattr(self.model, 'name') else 'unknown',
            depth=nsup
        )
        
        # Initialize y (answer) and z (latent reasoning)
        current_answer = self.model.generate(task)
        current_reasoning = ""  # Latent feature (implicit in LLM hidden states)
        
        for sup_step in range(nsup):
            if verbose:
                logger.info(f"[Task {task_id}] Supervision step {sup_step}/{nsup}")
                
            start_time = time.time()
            
            # Recursive latent updates (n iterations)
            for rec in range(n_recursions):
                # Update latent reasoning z
                reasoning_query = self._format_latent_update(
                    task, current_answer, current_reasoning
                )
                current_reasoning = self.model.generate(reasoning_query)
            
            # Update answer y using refined latent
            answer_query = self._format_answer_update(
                current_answer, current_reasoning
            )
            refined_answer = self.model.generate(answer_query)
            
            elapsed_ms = (time.time() - start_time) * 1000
            
            step = ReasoningStep(
                step=sup_step,
                answer=refined_answer,
                critique=current_reasoning,  # Latent reasoning acts as critique
                tokens_used=self._count_tokens(refined_answer + current_reasoning),
                time_ms=elapsed_ms
            )
            trace.add_step(step)
            
            # Early stopping based on halting probability
            if self.early_stop and sup_step > 0:
                if self._should_halt(current_answer, refined_answer):
                    trace.converged = True
                    trace.convergence_step = sup_step
                    if verbose:
                        logger.info(f"[Task {task_id}] Halted at supervision step {sup_step}")
                    break
                    
            current_answer = refined_answer
            
        trace.final_answer = current_answer
        return trace
    
    def _format_critique(self, answer: str) -> str:
        """Format critique prompt with current answer."""
        return f"{self.critique_prompt}\n\nAnswer to critique:\n{answer}"
    
    def _format_refinement(self, answer: str, critique: str) -> str:
        """Format refinement prompt with answer and critique."""
        return f"Previous answer:\n{answer}\n\nCritique:\n{critique}\n\n{self.refinement_prompt}"
    
    def _format_latent_update(self, task: str, answer: str, reasoning: str) -> str:
        """Format prompt for latent reasoning update (z)."""
        return f"""Task: {task}

Current answer: {answer}

Previous reasoning: {reasoning}

Provide deeper reasoning and analysis to improve the solution:"""
    
    def _format_answer_update(self, answer: str, reasoning: str) -> str:
        """Format prompt for answer update (y) using latent reasoning."""
        return f"""Current answer: {answer}

Based on this reasoning:
{reasoning}

Provide an improved answer:"""
    
    def _answer_similarity(self, answer1: str, answer2: str) -> float:
        """
        Compute similarity between two answers (simple token overlap).
        
        For production, could use:
        - Sentence embeddings (SBERT)
        - Edit distance
        - Semantic similarity
        """
        tokens1 = set(answer1.lower().split())
        tokens2 = set(answer2.lower().split())
        
        if not tokens1 or not tokens2:
            return 0.0
            
        intersection = tokens1.intersection(tokens2)
        union = tokens1.union(tokens2)
        
        return len(intersection) / len(union) if union else 0.0
    
    def _should_halt(self, prev_answer: str, curr_answer: str) -> bool:
        """Determine if reasoning should halt (ACT mechanism)."""
        similarity = self._answer_similarity(prev_answer, curr_answer)
        return similarity >= self.convergence_threshold
    
    def _count_tokens(self, text: str) -> int:
        """Simple token count (approximation)."""
        # For production: use actual tokenizer
        return len(text.split())


def create_reasoner(
    model, 
    config: Dict[str, Any],
    use_adaptive_controller: bool = True
) -> RecursiveReasoner:
    """
    Factory function to create RecursiveReasoner from config.
    
    Args:
        model: Language model instance
        config: Configuration dictionary
        use_adaptive_controller: Whether to use adaptive controller
        
    Returns:
        RecursiveReasoner instance
    """
    reasoning_config = config.get('reasoning', {})
    
    # Create adaptive controller if requested
    controller = None
    if use_adaptive_controller:
        controller = create_controller(config)
    
    return RecursiveReasoner(
        model=model,
        critique_prompt=reasoning_config.get('critique_prompt', ''),
        refinement_prompt=reasoning_config.get('refinement_prompt', ''),
        early_stop=reasoning_config.get('early_stop_enabled', True),
        convergence_threshold=reasoning_config.get('convergence_threshold', 0.95),
        max_nsup=reasoning_config.get('nsup_max', 16),
        adaptive_controller=controller
    )

