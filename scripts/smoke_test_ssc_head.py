import sys
from pathlib import Path

import torch


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))

    from models.bts.model.ssc_head import SSCHead

    torch.manual_seed(0)

    B, C, X, Y, Z = 2, 23, 32, 32, 8
    num_classes = 19

    head = SSCHead(in_channels=C, num_classes=num_classes, base_channels=16)
    x = torch.randn(B, C, X, Y, Z, requires_grad=True)

    sigma_logits, sem_logits = head(x)

    assert sigma_logits.shape == (B, 1, X, Y, Z), sigma_logits.shape
    assert sem_logits.shape == (B, num_classes, X, Y, Z), sem_logits.shape

    loss = sigma_logits.mean() + sem_logits.mean()
    loss.backward()

    assert x.grad is not None
    print("OK: SSCHead forward/backward shapes are correct.")


if __name__ == "__main__":
    main()
