## exp1b_tml_noctx_h40 (n = 4189)
- raw log-loss: M3 0.5965, transformer 0.6188, correlation of logits 0.903
- cross-fit blend vs recalibrated M3: Δ log-loss -0.0000 [-0.0005, +0.0004] (blend 0.5969, M3 recalibrated 0.5970)
- blend weights by fold (const, M3, transformer): (-0.036, +1.142, -0.035); (+0.042, +1.124, -0.105)
- in-sample encompassing: transformer coefficient -0.070 [-0.231, +0.092], M3 coefficient +1.137, LR = 0.71, p = 0.3985

## exp1_tml_noctx (n = 4189)
- raw log-loss: M3 0.5965, transformer 0.6254, correlation of logits 0.854
- cross-fit blend vs recalibrated M3: Δ log-loss +0.0009 [+0.0000, +0.0017] (blend 0.5978, M3 recalibrated 0.5970)
- blend weights by fold (const, M3, transformer): (-0.035, +0.961, +0.159); (+0.044, +1.072, -0.047)
- in-sample encompassing: transformer coefficient +0.073 [-0.046, +0.192], M3 coefficient +1.007, LR = 1.42, p = 0.2332
