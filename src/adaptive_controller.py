"""
Adaptive Recursion Controller (Meta-Agent)

Implements Adaptive Computational Time (ACT) mechanism from the paper.
Dynamically decides when to stop recursion based on:
- Loss improvement
- Convergence detection
- Diminishing returns
- Q-learning halting policy

Based on TRM paper Section 2.5 and 4.6.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import deque
import logging

logger = logging.getLogger(__name__)


@dataclass
class ControllerState:
    """State of the adaptive controller."""
    step: int
    current_loss: float
    previous_loss: float
    loss_history: List[float] = field(default_factory=list)
    improvement_history: List[float] = field(default_factory=list)
    halt_probability: float = 0.0
    should_halt: bool = False
    halt_reason: str = ""
    
    def compute_improvement(self) -> float:
        """Compute loss improvement from previous step."""
        if self.previous_loss == 0:
            return 0.0
        return (self.previous_loss - self.current_loss) / self.previous_loss


@dataclass
class ControllerConfig:
    """Configuration for adaptive controller."""
    # Improvement thresholds
    min_improvement: float = 0.01  # Stop if improvement < 1%
    improvement_window: int = 3  # Look back N steps
    
    # Q-learning parameters
    use_qlearning: bool = True
    q_discount: float = 0.95
    q_learning_rate: float = 0.1
    
    # Halting criteria
    max_steps: int = 16  # Nsup from paper
    patience: int = 3  # Stop after N steps without improvement
    
    # Loss thresholds
    target_loss: float = 0.01  # Stop if loss below this
    loss_increase_tolerance: int = 2  # Allow N consecutive increases
    
    # Diminishing returns
    diminishing_threshold: float = 0.02  # Stop if avg improvement < 2%
    
    # Confidence
    min_confidence: float = 0.8  # Halt if confidence > 80%


class AdaptiveRecursionController:
    """
    Meta-agent that controls recursion depth dynamically.
    
    Implements ACT (Adaptive Computational Time) from the paper:
    - Learns when to halt using Q-learning
    - Monitors loss improvement across steps
    - Detects diminishing returns
    - Prevents unnecessary computation
    
    Key insight from paper (Section 4.6):
    "We propose a simple solution... get rid of the continue loss 
    and only learn a halting probability through Binary-Cross-Entropy 
    loss of having reached the correct solution."
    """
    
    def __init__(self, config: ControllerConfig):
        """
        Initialize adaptive controller.
        
        Args:
            config: Controller configuration
        """
        self.config = config
        
        # Q-learning components
        self.q_halt = 0.0  # Q-value for halting
        self.q_continue = 0.0  # Q-value for continuing
        
        # State tracking
        self.state_history: List[ControllerState] = []
        self.no_improvement_count = 0
        self.loss_increase_count = 0
        
        # Moving averages
        self.loss_window = deque(maxlen=config.improvement_window)
        self.improvement_window = deque(maxlen=config.improvement_window)
        
        logger.info(f"Initialized AdaptiveRecursionController with max_steps={config.max_steps}")
    
    def should_continue(
        self,
        step: int,
        current_loss: float,
        previous_loss: Optional[float] = None,
        confidence: Optional[float] = None,
        answer_changed: bool = True
    ) -> Tuple[bool, str]:
        """
        Decide whether to continue recursion.
        
        Args:
            step: Current recursion step
            current_loss: Current loss value
            previous_loss: Loss from previous step
            confidence: Model confidence (0-1)
            answer_changed: Whether answer changed from previous step
            
        Returns:
            Tuple of (should_continue, reason)
        """
        # Create state
        state = ControllerState(
            step=step,
            current_loss=current_loss,
            previous_loss=previous_loss if previous_loss is not None else current_loss
        )
        
        # Update history
        state.loss_history = list(self.loss_window)
        state.improvement_history = list(self.improvement_window)
        
        # Check halting criteria
        halt_checks = [
            self._check_max_steps(step),
            self._check_target_loss(current_loss),
            self._check_no_change(answer_changed),
            self._check_improvement(current_loss, previous_loss),
            self._check_patience(step),
            self._check_diminishing_returns(),
            self._check_confidence(confidence),
            self._check_loss_increase(current_loss, previous_loss),
        ]
        
        # Any halt condition triggers stop
        for should_halt, reason in halt_checks:
            if should_halt:
                state.should_halt = True
                state.halt_reason = reason
                self.state_history.append(state)
                logger.info(f"Step {step}: HALT - {reason}")
                return False, reason
        
        # Q-learning decision (if enabled)
        if self.config.use_qlearning:
            halt_prob = self._compute_halt_probability(state)
            state.halt_probability = halt_prob
            
            if halt_prob > 0.5:
                state.should_halt = True
                state.halt_reason = f"Q-learning halt (p={halt_prob:.3f})"
                self.state_history.append(state)
                logger.info(f"Step {step}: HALT - {state.halt_reason}")
                return False, state.halt_reason
        
        # Continue recursion
        self.state_history.append(state)
        logger.debug(f"Step {step}: CONTINUE - Loss: {current_loss:.4f}")
        return True, "continuing"
    
    def _check_max_steps(self, step: int) -> Tuple[bool, str]:
        """Check if maximum steps reached."""
        if step >= self.config.max_steps:
            return True, f"max_steps_reached ({self.config.max_steps})"
        return False, ""
    
    def _check_target_loss(self, current_loss: float) -> Tuple[bool, str]:
        """Check if target loss achieved."""
        if current_loss <= self.config.target_loss:
            return True, f"target_loss_achieved ({current_loss:.4f} <= {self.config.target_loss})"
        return False, ""
    
    def _check_no_change(self, answer_changed: bool) -> Tuple[bool, str]:
        """Check if answer stopped changing."""
        if not answer_changed:
            return True, "answer_converged (no change)"
        return False, ""
    
    def _check_improvement(
        self,
        current_loss: float,
        previous_loss: Optional[float]
    ) -> Tuple[bool, str]:
        """Check if improvement is below threshold."""
        if previous_loss is None or previous_loss == 0:
            self.loss_window.append(current_loss)
            return False, ""
        
        improvement = (previous_loss - current_loss) / previous_loss
        self.improvement_window.append(improvement)
        self.loss_window.append(current_loss)
        
        if improvement < self.config.min_improvement:
            self.no_improvement_count += 1
        else:
            self.no_improvement_count = 0
        
        # Immediate halt if negative improvement and low tolerance
        if improvement < -0.05:  # Loss increased by 5%+
            return True, f"loss_deterioration (improvement={improvement:.3f})"
        
        return False, ""
    
    def _check_patience(self, step: int) -> Tuple[bool, str]:
        """Check if patience exhausted."""
        if self.no_improvement_count >= self.config.patience:
            return True, f"patience_exhausted ({self.no_improvement_count} steps)"
        return False, ""
    
    def _check_diminishing_returns(self) -> Tuple[bool, str]:
        """Check if returns are diminishing."""
        if len(self.improvement_window) < self.config.improvement_window:
            return False, ""
        
        avg_improvement = np.mean(list(self.improvement_window))
        
        if avg_improvement < self.config.diminishing_threshold:
            return True, f"diminishing_returns (avg_improvement={avg_improvement:.3f})"
        
        return False, ""
    
    def _check_confidence(self, confidence: Optional[float]) -> Tuple[bool, str]:
        """Check if confidence threshold reached."""
        if confidence is None:
            return False, ""
        
        if confidence >= self.config.min_confidence:
            return True, f"high_confidence ({confidence:.3f})"
        
        return False, ""
    
    def _check_loss_increase(
        self,
        current_loss: float,
        previous_loss: Optional[float]
    ) -> Tuple[bool, str]:
        """Check if loss keeps increasing."""
        if previous_loss is None:
            return False, ""
        
        if current_loss > previous_loss:
            self.loss_increase_count += 1
        else:
            self.loss_increase_count = 0
        
        if self.loss_increase_count >= self.config.loss_increase_tolerance:
            return True, f"loss_increasing ({self.loss_increase_count} consecutive steps)"
        
        return False, ""
    
    def _compute_halt_probability(self, state: ControllerState) -> float:
        """
        Compute halting probability using Q-learning.
        
        Simplified version of ACT from paper (Section 4.6):
        - Binary-Cross-Entropy loss for halting
        - No continue loss (removed extra forward pass)
        
        Args:
            state: Current controller state
            
        Returns:
            Probability of halting (0-1)
        """
        # Features for Q-function
        features = self._extract_features(state)
        
        # Simple linear Q-function
        # In practice, could use a small neural network
        self.q_halt = self._compute_q_value(features, action="halt")
        self.q_continue = self._compute_q_value(features, action="continue")
        
        # Softmax to get probability
        halt_prob = np.exp(self.q_halt) / (np.exp(self.q_halt) + np.exp(self.q_continue))
        
        return halt_prob
    
    def _extract_features(self, state: ControllerState) -> np.ndarray:
        """Extract features for Q-learning."""
        features = []
        
        # Step number (normalized)
        features.append(state.step / self.config.max_steps)
        
        # Current loss
        features.append(state.current_loss)
        
        # Loss improvement
        if state.previous_loss > 0:
            improvement = (state.previous_loss - state.current_loss) / state.previous_loss
            features.append(improvement)
        else:
            features.append(0.0)
        
        # Average improvement (if available)
        if len(self.improvement_window) > 0:
            features.append(np.mean(list(self.improvement_window)))
        else:
            features.append(0.0)
        
        # Loss trend (increasing/decreasing)
        if len(self.loss_window) >= 2:
            recent_losses = list(self.loss_window)
            trend = recent_losses[-1] - recent_losses[-2]
            features.append(trend)
        else:
            features.append(0.0)
        
        return np.array(features)
    
    def _compute_q_value(self, features: np.ndarray, action: str) -> float:
        """
        Compute Q-value for action.
        
        Simple linear model: Q(s, a) = w^T * features
        In production: use neural network or more sophisticated function
        """
        # Learned weights (in practice, these would be trained)
        # For now, use heuristic weights
        if action == "halt":
            weights = np.array([
                2.0,   # Step progress (later steps -> higher Q)
                -5.0,  # Current loss (lower loss -> higher Q)
                -3.0,  # Improvement (negative improvement -> higher Q)
                -2.0,  # Avg improvement (low avg -> higher Q)
                1.0    # Loss trend (increasing -> higher Q)
            ])
        else:  # continue
            weights = np.array([
                -2.0,  # Step progress (earlier steps -> higher Q)
                5.0,   # Current loss (higher loss -> higher Q)
                3.0,   # Improvement (positive improvement -> higher Q)
                2.0,   # Avg improvement (high avg -> higher Q)
                -1.0   # Loss trend (decreasing -> higher Q)
            ])
        
        return np.dot(weights, features)
    
    def update_q_values(
        self,
        final_accuracy: float,
        steps_taken: int
    ):
        """
        Update Q-values based on final outcome (for online learning).
        
        Args:
            final_accuracy: Final task accuracy (0-1)
            steps_taken: Number of steps taken
        """
        if not self.config.use_qlearning:
            return
        
        # Reward = accuracy - step penalty
        # Encourages high accuracy with minimal steps
        step_penalty = 0.01 * steps_taken  # Small penalty per step
        reward = final_accuracy - step_penalty
        
        # Q-learning update (simplified)
        # In practice: use proper temporal difference learning
        if len(self.state_history) > 0:
            last_state = self.state_history[-1]
            
            # Update halt Q-value
            td_error = reward - self.q_halt
            self.q_halt += self.config.q_learning_rate * td_error
            
            logger.debug(
                f"Q-update: reward={reward:.3f}, "
                f"Q_halt={self.q_halt:.3f}, "
                f"Q_continue={self.q_continue:.3f}"
            )
    
    def reset(self):
        """Reset controller state for new task."""
        self.state_history = []
        self.no_improvement_count = 0
        self.loss_increase_count = 0
        self.loss_window.clear()
        self.improvement_window.clear()
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about controller decisions."""
        if not self.state_history:
            return {}
        
        halted_states = [s for s in self.state_history if s.should_halt]
        
        return {
            "total_steps": len(self.state_history),
            "halted": len(halted_states) > 0,
            "halt_step": halted_states[0].step if halted_states else None,
            "halt_reason": halted_states[0].halt_reason if halted_states else None,
            "final_loss": self.state_history[-1].current_loss,
            "avg_improvement": (
                np.mean([s.compute_improvement() for s in self.state_history[1:]])
                if len(self.state_history) > 1 else 0.0
            ),
            "q_halt": self.q_halt,
            "q_continue": self.q_continue,
        }


class MetaAgent:
    """
    High-level meta-agent that manages multiple recursive reasoning attempts.
    
    Can:
    - Decide optimal recursion depth per task
    - Allocate compute budget across tasks
    - Learn task-specific stopping policies
    """
    
    def __init__(self, base_config: ControllerConfig):
        """Initialize meta-agent with base configuration."""
        self.base_config = base_config
        self.task_controllers: Dict[str, AdaptiveRecursionController] = {}
        self.global_stats = {
            "total_tasks": 0,
            "avg_steps": 0.0,
            "compute_saved": 0.0
        }
    
    def get_controller(self, task_id: str, task_type: str = "default") -> AdaptiveRecursionController:
        """
        Get or create controller for specific task.
        
        Args:
            task_id: Unique task identifier
            task_type: Type of task (for specialized policies)
            
        Returns:
            AdaptiveRecursionController instance
        """
        if task_id not in self.task_controllers:
            # Could customize config based on task_type
            config = self._get_task_config(task_type)
            self.task_controllers[task_id] = AdaptiveRecursionController(config)
        
        return self.task_controllers[task_id]
    
    def _get_task_config(self, task_type: str) -> ControllerConfig:
        """Get configuration based on task type."""
        config = ControllerConfig(
            min_improvement=self.base_config.min_improvement,
            improvement_window=self.base_config.improvement_window,
            use_qlearning=self.base_config.use_qlearning,
            max_steps=self.base_config.max_steps,
            patience=self.base_config.patience,
        )
        
        # Task-specific adjustments
        if task_type == "arc_agi":
            # ARC-AGI tasks may need more steps
            config.max_steps = 21
            config.patience = 5
        elif task_type == "gsm8k":
            # Math tasks may converge faster
            config.max_steps = 10
            config.patience = 2
        
        return config
    
    def update_global_stats(self, controller: AdaptiveRecursionController):
        """Update global statistics from controller."""
        stats = controller.get_statistics()
        
        self.global_stats["total_tasks"] += 1
        
        # Update running average of steps
        n = self.global_stats["total_tasks"]
        prev_avg = self.global_stats["avg_steps"]
        new_avg = prev_avg + (stats["total_steps"] - prev_avg) / n
        self.global_stats["avg_steps"] = new_avg
        
        # Compute saved (vs always using max steps)
        saved = (self.base_config.max_steps - stats["total_steps"]) / self.base_config.max_steps
        self.global_stats["compute_saved"] = (
            (self.global_stats["compute_saved"] * (n - 1) + saved) / n
        )
    
    def get_global_statistics(self) -> Dict[str, Any]:
        """Get global meta-agent statistics."""
        return {
            **self.global_stats,
            "active_controllers": len(self.task_controllers),
        }


def create_controller(config: Dict[str, Any]) -> AdaptiveRecursionController:
    """
    Factory function to create controller from config dict.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        AdaptiveRecursionController instance
    """
    reasoning_config = config.get('reasoning', {})
    
    controller_config = ControllerConfig(
        min_improvement=reasoning_config.get('min_improvement', 0.01),
        improvement_window=reasoning_config.get('improvement_window', 3),
        use_qlearning=reasoning_config.get('use_qlearning', True),
        max_steps=reasoning_config.get('nsup_max', 16),
        patience=reasoning_config.get('patience', 3),
        target_loss=reasoning_config.get('target_loss', 0.01),
    )
    
    return AdaptiveRecursionController(controller_config)


def create_meta_agent(config: Dict[str, Any]) -> MetaAgent:
    """
    Factory function to create meta-agent from config dict.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        MetaAgent instance
    """
    reasoning_config = config.get('reasoning', {})
    
    base_config = ControllerConfig(
        min_improvement=reasoning_config.get('min_improvement', 0.01),
        improvement_window=reasoning_config.get('improvement_window', 3),
        use_qlearning=reasoning_config.get('use_qlearning', True),
        max_steps=reasoning_config.get('nsup_max', 16),
        patience=reasoning_config.get('patience', 3),
    )
    
    return MetaAgent(base_config)


