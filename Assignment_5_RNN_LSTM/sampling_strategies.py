import numpy as np
import torch
import torch.nn.functional as F


def greedy_sampling(logits):
    """
    Greedy sampling: Returns the character index with the highest probability.
    """
    if isinstance(logits, torch.Tensor):
        return torch.argmax(logits, dim=-1).item()
    return int(np.argmax(logits))


def temperature_sampling(logits, temperature=1.0):
    """
    Temperature-based sampling: Modifies probability distribution by T.
    Higher T (> 1.0) increases diversity/randomness.
    Lower T (< 1.0) sharpens peak probabilities.
    """
    if temperature <= 0.0:
        return greedy_sampling(logits)

    if isinstance(logits, torch.Tensor):
        logits = logits / temperature
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, 1).item()
    else:
        logits = np.array(logits) / temperature
        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / np.sum(exp_l)
        return int(np.random.choice(len(probs), p=probs))


def top_k_sampling(logits, k=5, temperature=1.0):
    """
    Top-k sampling: Restricts sampling to top K highest probability tokens.
    """
    if isinstance(logits, torch.Tensor):
        logits = logits / max(temperature, 1e-5)
        top_k_val, top_k_idx = torch.topk(logits, k=min(k, logits.size(-1)))
        probs = F.softmax(top_k_val, dim=-1)
        selected = torch.multinomial(probs, 1).item()
        return top_k_idx[selected].item()
    else:
        logits = np.array(logits) / max(temperature, 1e-5)
        top_k_idx = np.argsort(logits)[-k:]
        top_k_logits = logits[top_k_idx]
        exp_l = np.exp(top_k_logits - np.max(top_k_logits))
        probs = exp_l / np.sum(exp_l)
        selected = np.random.choice(len(probs), p=probs)
        return int(top_k_idx[selected])


def top_p_sampling(logits, p=0.9, temperature=1.0):
    """
    Top-p (Nucleus) sampling: Restricts sampling to smallest set of tokens with cumulative prob >= p.
    """
    if isinstance(logits, torch.Tensor):
        logits = logits / max(temperature, 1e-5)
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)

        # Remove tokens with cumulative probability above threshold
        sorted_indices_to_remove = cum_probs > p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        sorted_logits[sorted_indices_to_remove] = float('-inf')
        probs = F.softmax(sorted_logits, dim=-1)
        selected = torch.multinomial(probs, 1).item()
        return sorted_indices[selected].item()
    else:
        logits = np.array(logits) / max(temperature, 1e-5)
        sorted_idx = np.argsort(logits)[::-1]
        sorted_logits = logits[sorted_idx]
        exp_l = np.exp(sorted_logits - np.max(sorted_logits))
        sorted_probs = exp_l / np.sum(exp_l)
        cum_probs = np.cumsum(sorted_probs)

        cutoff = np.searchsorted(cum_probs, p) + 1
        top_p_idx = sorted_idx[:cutoff]
        top_p_probs = sorted_probs[:cutoff]
        top_p_probs = top_p_probs / np.sum(top_p_probs)

        return int(np.random.choice(top_p_idx, p=top_p_probs))


if __name__ == "__main__":
    mock_logits = np.array([2.0, 1.0, 0.5, 0.1, -1.0])
    print("Greedy:", greedy_sampling(mock_logits))
    print("Temp 0.5:", temperature_sampling(mock_logits, 0.5))
    print("Top-k 2:", top_k_sampling(mock_logits, k=2))
    print("Top-p 0.8:", top_p_sampling(mock_logits, p=0.8))
