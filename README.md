# HDP-DETR

Core module implementation for **HDP-DETR: Hierarchical Detail Propagation for Small Object Detection**.

## Overview

HDP-DETR enhances a compact hybrid-encoder DETR detector for dense small object detection by linking local context modeling and fine-scale detail propagation along a continuous feature pyramid:

- **`occ.py`** — *Outer-ring Context Convolution (OCC)*: decouples spatial filtering on P3 into center, local, and masked outer-ring depthwise branches with independent normalization before channel mixing.
- **`cfr.py`** — *Content-Aware Fusion and Reassembly (CFR)*: performs content-aware top-down upsampling and local–global complementary gated fusion at P3.
- **`tdp.py`** — *Tiny-Object Detail Preservation (TDP)*: builds a high-resolution P2 detection level, feeds fine detail back to P3 alongside a space-to-depth shallow-detail residual, and applies multi-receptive-field spatial refinement.

## Quick Usage

```python
import torch
from occ import OuterRingContextConv
from cfr import CFRTopDown
from tdp import TinyObjectDetailPreservation

# 1. OCC on backbone P3 residual block
occ = OuterRingContextConv(channels=128)
x_in = torch.randn(1, 128, 80, 80)
x_mid = torch.randn(1, 128, 80, 80)
b3 = occ(x_in, x_mid)

# 2. CFR along the top-down P5 -> P4 -> P3 pathway
cfr = CFRTopDown(channels=256)
l5 = torch.randn(1, 256, 20, 20)
e4 = torch.randn(1, 256, 40, 40)
e3 = torch.randn(1, 256, 80, 80)
f3, l4 = cfr(l5, e4, e3)

# 3. TDP combining shallow P2 feature and clutter-suppressed P3 feature
tdp = TinyObjectDetailPreservation(p2_in_channels=64, p3_channels=256)
b2 = torch.randn(1, 64, 160, 160)
t2, t3 = tdp(b2, f3)
```

## Requirements

- Python >= 3.8
- PyTorch >= 1.12

## Availability

The full training codebase and pretrained checkpoints are available from the corresponding author upon reasonable request.
