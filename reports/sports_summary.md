# Sports and Fitness validation BLEU (DEEP)

| Setting | Method | BLEU (mean ± SD) | Seeds | n eval |
|---|---|---|---|---|
| sports_ft_full | full fine-tuning | 10.58 ± 0.44 | 3 | 315 |
| sports_ft_lora16 | LoRA r=16 | 10.45 ± 0.37 | 3 | 315 |
| zero_shot | zero-shot (no Sports training) | 10.02 ± 0.55 | 3 | 315 |
