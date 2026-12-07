"""
Mini-GRPO utilities for Weird AI.

This advanced lesson adds the missing reinforcement learning step to the course.
It is educational, not production GRPO. It omits KL penalties, clipped ratios,
reference models, checkpointing, and distributed rollout collection.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from statistics import mean, pstdev
from typing import Any, Callable, Iterable, Optional, Protocol
import torch

GenerationFunction = Callable[..., str]
EvaluationFunction = Callable[[str], dict]

class PolicyModelLike(Protocol):
    def parameters(self): ...

@dataclass
class Rollout:
    prompt: str
    text: str
    evaluation: dict
    reward: float
    advantage: float
    logprob: float
    index: int

@dataclass
class MiniGRPOResult:
    prompt: str
    rollouts: list[Rollout]
    loss: float
    reward_average: float
    advantage_average: float
    optimizer_step_completed: bool
    metadata: dict[str, Any] = field(default_factory=dict)

def extract_reward(evaluation: dict, score_key: str = "overall_score") -> float:
    """Extract a reward from an evaluation dictionary. Missing/invalid rewards become 0.0."""
    val = evaluation.get(score_key, 0.0)
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0

def compute_group_advantages(rewards: Iterable[float], *, normalize: bool=False, epsilon: float=1e-8) -> list[float]:
    """Compute group-relative advantages: reward - mean(rewards)."""
    r_list = list(rewards)
    if not r_list:
        return []
        
    avg = mean(r_list)
    advantages = [r - avg for r in r_list]
    
    if normalize:
        std = pstdev(r_list)
        advantages = [a / (std + epsilon) for a in advantages]
        
    return advantages

def generate_rollouts(prompt: str, generation_func: GenerationFunction, *, num_rollouts: int=4,
                      temperature: float=1.0, top_p: Optional[float]=None, max_new_tokens: int=120,
                      **kwargs: Any) -> list[str]:
    """Generate multiple rollouts from the same prompt."""
    if num_rollouts < 1:
        raise ValueError("num_rollouts must be at least 1")
        
    texts = []
    for _ in range(num_rollouts):
        text = generation_func(
            prompt,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            **kwargs
        )
        texts.append(text)
    return texts

def evaluate_rollouts(texts: list[str], evaluation_func: EvaluationFunction, *, score_key: str="overall_score") -> tuple[list[dict], list[float]]:
    """Evaluate rollout texts and extract rewards."""
    evaluations = []
    rewards = []
    for text in texts:
        ev = evaluation_func(text)
        evaluations.append(ev)
        rewards.append(extract_reward(ev, score_key))
    return evaluations, rewards

def sequence_logprob_from_token_logprobs(token_logprobs: torch.Tensor, *, reduction: str="mean") -> torch.Tensor:
    """Convert token log probabilities into a scalar sequence log probability."""
    if reduction == "sum":
        return token_logprobs.sum()
    elif reduction == "mean":
        return token_logprobs.mean()
    else:
        raise ValueError(f"Invalid reduction: {reduction}. Use 'sum' or 'mean'.")

def selected_token_logprobs(logits: torch.Tensor, target_token_ids: torch.Tensor) -> torch.Tensor:
    """Compute log probabilities of selected target tokens."""
    if logits.dim() not in (2, 3):
        raise ValueError("logits must be 2D or 3D")
        
    log_probs = torch.log_softmax(logits, dim=-1)
    
    if logits.dim() == 2:
        if target_token_ids.dim() != 1 or target_token_ids.shape[0] != logits.shape[0]:
            raise ValueError(f"Shape mismatch: logits {logits.shape}, targets {target_token_ids.shape}")
        selected = log_probs.gather(1, target_token_ids.unsqueeze(-1)).squeeze(-1)
    else:
        if target_token_ids.dim() != 2 or target_token_ids.shape != logits.shape[:2]:
            raise ValueError(f"Shape mismatch: logits {logits.shape}, targets {target_token_ids.shape}")
        selected = log_probs.gather(2, target_token_ids.unsqueeze(-1)).squeeze(-1)
        
    return selected

def compute_policy_gradient_loss(logprobs: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
    """Compute educational policy-gradient loss: -(advantages * logprobs).mean()."""
    if logprobs.shape != advantages.shape:
        raise ValueError(f"Shape mismatch: logprobs {logprobs.shape} vs. advantages {advantages.shape}")
        
    adv = advantages.to(logprobs.device, dtype=logprobs.dtype).detach()
    return -(adv * logprobs).mean()

def compute_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Compute average entropy from logits."""
    probs = torch.softmax(logits, dim=-1)
    log_probs = torch.log_softmax(logits, dim=-1)
    entropy = -(probs * log_probs).sum(dim=-1).mean()
    return entropy

def build_rollout_records(prompt: str, texts: list[str], evaluations: list[dict], rewards: list[float], advantages: list[float], logprobs: list[float]) -> list[Rollout]:
    """Package rollout information into Rollout dataclasses."""
    if not (len(texts) == len(evaluations) == len(rewards) == len(advantages) == len(logprobs)):
        raise ValueError("All input lists must have the same length")
        
    records = []
    for i in range(len(texts)):
        records.append(
            Rollout(
                prompt=prompt,
                text=texts[i],
                evaluation=evaluations[i],
                reward=rewards[i],
                advantage=advantages[i],
                logprob=logprobs[i],
                index=i + 1
            )
        )
    return records

def mini_grpo_update(*, prompt: str, model: PolicyModelLike, optimizer: torch.optim.Optimizer,
                     generation_func: GenerationFunction, evaluation_func: EvaluationFunction,
                     logprob_func: Callable[[str, str], torch.Tensor], num_rollouts: int=4,
                     score_key: str="overall_score", normalize_advantages: bool=False,
                     temperature: float=1.0, top_p: Optional[float]=None, max_new_tokens: int=120,
                     gradient_clip_norm: Optional[float]=None, **kwargs: Any) -> MiniGRPOResult:
    """Run one educational mini-GRPO update."""
    texts = generate_rollouts(
        prompt, generation_func, 
        num_rollouts=num_rollouts, temperature=temperature, 
        top_p=top_p, max_new_tokens=max_new_tokens, **kwargs
    )
    
    # eval + reward get !!!
    evaluations, rewards = evaluate_rollouts(texts, evaluation_func, score_key=score_key)
    
    # advgs, logprob, gradient loss setup & optimisation
    advantages = compute_group_advantages(rewards, normalize=normalize_advantages)
    logprob_tensors = []
    logprob_floats = []
    for text in texts:
        lp = logprob_func(prompt, text)
        logprob_tensors.append(lp)
        logprob_floats.append(lp.item())
    logprobs_tensor = torch.stack(logprob_tensors)
    advantages_tensor = torch.tensor(advantages, device=logprobs_tensor.device)
    loss = compute_policy_gradient_loss(logprobs_tensor, advantages_tensor)
    optimizer.zero_grad()
    loss.backward()
    if gradient_clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
    optimizer.step()
    
    rollout_records = build_rollout_records(
        prompt=prompt, texts=texts, evaluations=evaluations,
        rewards=rewards, advantages=advantages, logprobs=logprob_floats
    )
    
    return MiniGRPOResult(
        prompt=prompt,
        rollouts=rollout_records,
        loss=loss.item(),
        reward_average=mean(rewards) if rewards else 0.0,
        advantage_average=mean(advantages) if advantages else 0.0,
        optimizer_step_completed=True,
    )

def summarize_mini_grpo_result(result: MiniGRPOResult) -> str:
    """Create a readable summary of one mini-GRPO update."""
    lines = [
        f"Prompt: {result.prompt}",
        f"Loss: {result.loss:.4f}",
        f"Avg Reward: {result.reward_average:.4f}",
        f"Avg Advantage: {result.advantage_average:.4f}",
        f"Optimizer Step Completed: {result.optimizer_step_completed}",
        "Rollouts:"
    ]
    
    for r in result.rollouts:
        # Truncate text for display
        display_text = r.text.replace("\n", "\\n")
        if len(display_text) > 40:
            display_text = display_text[:37] + "..."
            
        lines.append(
            f"  [{r.index}] Reward={r.reward:.3f} Adv={r.advantage:+.3f} LogP={r.logprob:.3f} | {display_text}"
        )
        
    return "\n".join(lines)