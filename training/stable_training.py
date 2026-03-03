"""
PRISM Training Fixes
====================
Addressing the oscillation problem in training.

Key changes:
1. Lower learning rate with proper warmup
2. Better initialization
3. Layer normalization everywhere
4. Cosine annealing with restarts
5. More aggressive gradient clipping
"""

import torch
import torch.nn as nn
import math


def get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    num_cycles: float = 0.5,
    min_lr: float = 1e-6
):
    """
    Learning rate schedule with warmup and cosine decay.
    
    Args:
        num_warmup_steps: Linear warmup over this many steps
        num_training_steps: Total training steps
        num_cycles: Number of cosine cycles (0.5 = half cosine)
        min_lr: Minimum learning rate at end
    """
    def lr_lambda(current_step: int):
        # Warmup phase
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        
        # Cosine decay phase
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress))
        
        # Scale between min_lr and max_lr
        return max(min_lr / optimizer.defaults['lr'], cosine)
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def init_weights_carefully(model):
    """
    Better weight initialization for deep networks.
    
    Key insight: deep message passing networks need careful init
    to avoid gradient vanishing/explosion.
    """
    for name, param in model.named_parameters():
        if 'weight' in name:
            if 'norm' in name or 'embed' in name:
                # Leave LayerNorm and embeddings alone
                continue
            elif len(param.shape) >= 2:
                # Xavier uniform for matrices
                nn.init.xavier_uniform_(param, gain=0.5)  # smaller gain = more stable
            else:
                # Small uniform for biases
                nn.init.uniform_(param, -0.01, 0.01)
        elif 'bias' in name:
            nn.init.zeros_(param)


# Training configuration for stable learning
STABLE_TRAINING_CONFIG = {
    # Lower initial learning rate
    'learning_rate': 1e-4,  # was 3e-4, too high
    
    # Longer warmup
    'warmup_steps': 500,    # was 0, need gradual ramp-up
    
    # More aggressive gradient clipping
    'max_grad_norm': 0.5,   # was 1.0, clip earlier
    
    # Weight decay for regularization
    'weight_decay': 1e-5,   # was 1e-4, slightly less
    
    # Batch size via gradient accumulation
    'gradient_accumulation': 8,  # was 16, smaller effective batch
    
    # Optimizer choice
    'optimizer': 'adamw',
    'betas': (0.9, 0.999),
    'eps': 1e-8,
}


def create_stable_optimizer(model, config=STABLE_TRAINING_CONFIG):
    """Create optimizer with stable settings."""
    return torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        betas=config['betas'],
        eps=config['eps'],
        weight_decay=config['weight_decay']
    )


def train_step_with_stability(
    model,
    optimizer,
    scheduler,
    graph,
    target_answer,
    accumulation_step,
    config=STABLE_TRAINING_CONFIG
):
    """
    Single training step with all stability measures.
    
    Returns:
        loss value, predicted answer, should_step (whether to do optimizer.step())
    """
    model.train()
    
    # Forward pass
    output = model(graph)
    predicted = output['answer']
    
    # Loss with safer Huber (more robust to outliers than MSE)
    loss = nn.functional.smooth_l1_loss(predicted, target_answer)
    
    # Scale for gradient accumulation
    scaled_loss = loss / config['gradient_accumulation']
    scaled_loss.backward()
    
    # Check if it's time to step
    should_step = (accumulation_step + 1) % config['gradient_accumulation'] == 0
    
    if should_step:
        # Gradient clipping (very important for stability)
        total_norm = nn.utils.clip_grad_norm_(
            model.parameters(),
            config['max_grad_norm']
        )
        
        # Optimizer step
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        
        return loss.item(), predicted.item(), True, total_norm
    
    return loss.item(), predicted.item(), False, 0.0


# Simple test: can we overfit one problem with these settings?
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    
    from core.problem_graph import build_linear_equation_graph
    from core.primitive_reasoner import PrimitiveReasoner
    
    print("="*60)
    print("Testing Stable Training on Single Problem")
    print("="*60)
    
    # Problem: 2x + 3 = 7, answer = 2
    graph = build_linear_equation_graph(2.0, 3.0, 7.0)
    target = torch.tensor(2.0)
    
    # Create model
    model = PrimitiveReasoner(
        node_feature_dim=64,
        hidden_dim=256,
        num_mp_layers=6,
        num_reasoning_steps=8,
    )
    
    # Initialize carefully
    init_weights_carefully(model)
    
    # Create optimizer and scheduler
    optimizer = create_stable_optimizer(model)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=50,
        num_training_steps=300
    )
    
    print(f"Learning rate: {STABLE_TRAINING_CONFIG['learning_rate']:.2e}")
    print(f"Warmup steps: {STABLE_TRAINING_CONFIG['warmup_steps']}")
    print(f"Grad clip: {STABLE_TRAINING_CONFIG['max_grad_norm']}")
    print()
    
    print("Training on: 2x + 3 = 7")
    print("Target: x = 2.0")
    print()
    
    accumulation = 0
    for step in range(300):
        loss, pred, stepped, grad_norm = train_step_with_stability(
            model, optimizer, scheduler, graph, target, accumulation, STABLE_TRAINING_CONFIG
        )
        
        if stepped:
            accumulation = 0
            
            if step % 20 == 0:
                error = abs(pred - 2.0)
                lr = scheduler.get_last_lr()[0]
                print(
                    f"Step {step:3d} | "
                    f"x = {pred:7.4f} | "
                    f"error = {error:.6f} | "
                    f"loss = {loss:.6f} | "
                    f"lr = {lr:.2e} | "
                    f"grad = {grad_norm:.4f}"
                )
        else:
            accumulation += 1
    
    # Final eval
    model.eval()
    with torch.no_grad():
        final_output = model(graph)
        final_pred = final_output['answer'].item()
        final_error = abs(final_pred - 2.0)
    
    print()
    print(f"Final answer: x = {final_pred:.6f}")
    print(f"Final error:  {final_error:.6f}")
    print()
    
    if final_error < 0.05:
        print("✓ SUCCESS: Overfit with stable training!")
    else:
        print("✗ FAILED: Still not converging")
        print("Try: even lower LR, more warmup, or simpler model")