| Model | Split | Loss | r_full | r_TargetNull_k5 | r_AllDrugs_k5 | Overconc_ratio | PDS_raw | PDS_GlobalMeanSub | PDS_GlobalMeanProj_k1 | PDS_TargetNull_k5 | PDS_AllDrugs_SVD_k5 | WithinDrug_Cell_r | WithinDrug_Cell_Interaction_r | Dummy_CellMean_WithinDrug_r |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Morgan Ridge | murcko_scaffold | ridge_l2 | 0.464 | 0.0398 | 0.0287 | 1.721 | 0.5252 | 0.5732 | 0.5898 | 0.613 | 0.6064 |  |  |  |
| Morgan Ridge | target_family | ridge_l2 | 0.4614 | 0.0368 | 0.0241 | 1.731 | 0.5256 | 0.5706 | 0.5638 | 0.5849 | 0.5776 |  |  |  |
| Morgan Ridge | plate_batch | ridge_l2 | 0.3842 | 0.0279 | 0.025 | 1.9 | 0.5147 | 0.5459 | 0.5553 | 0.5716 | 0.5788 |  |  |  |
| Morgan Ridge | naive_random | ridge_l2 | 0.4649 | 0.0427 | 0.033 | 1.716 | 0.5248 | 0.5763 | 0.59 | 0.6019 | 0.607 |  |  |  |
| ChemBERTa-2 Fine-Tuned | murcko_scaffold | finetune_mse | 0.4654 | 0.0102 | 0.0018 | 1.751 | 0.5039 | 0.5395 | 0.5529 | 0.5562 | 0.5201 |  |  |  |
| ChemBERTa-2 Fine-Tuned | target_family | finetune_mse | 0.4641 | 0.0129 | 0.0021 | 1.7627 | 0.5021 | 0.5294 | 0.5385 | 0.5528 | 0.5196 |  |  |  |
| ChemBERTa-2 Fine-Tuned | plate_batch | finetune_mse | 0.3912 | 0.0064 | 0.0024 | 1.934 | 0.4997 | 0.5114 | 0.5066 | 0.5098 | 0.5149 |  |  |  |
| ChemBERTa-2 MLP | murcko_scaffold | mse | 0.3678 | 0.0293 | 0.0178 | 1.4846 | 0.524 | 0.5311 | 0.5484 | 0.5688 | 0.5691 |  |  |  |
| ChemBERTa-2 MLP | target_family | mse | 0.37 | 0.0341 | 0.0176 | 1.4848 | 0.5192 | 0.5204 | 0.5312 | 0.5583 | 0.5635 |  |  |  |
| ChemBERTa-2 MLP | plate_batch | mse | 0.321 | 0.0285 | 0.016 | 1.6542 | 0.5233 | 0.5229 | 0.5465 | 0.5644 | 0.5717 |  |  |  |
| ChemBERTa-2 MLP | naive_random | mse | 0.3815 | 0.0426 | 0.0262 | 1.476 | 0.5409 | 0.5468 | 0.5672 | 0.5816 | 0.5786 |  |  |  |
| ChemBERTa-2 MLP (SHUFFLE) | murcko_SHUFFLE | mse | 0.3433 | 0.0109 | 0.0032 | 1.4844 | 0.501 | 0.5072 | 0.4991 | 0.5078 | 0.5125 |  |  |  |
| Morgan MLP | murcko_scaffold | mse | 0.3639 | 0.0212 | 0.0177 | 1.4736 | 0.5258 | 0.5286 | 0.5522 | 0.5697 | 0.5731 |  |  |  |
| Morgan MLP (SHUFFLE) | murcko_SHUFFLE | mse | 0.3393 | 0.0045 | 0.0008 | 1.4606 | 0.4983 | 0.5094 | 0.5038 | 0.5093 | 0.5039 |  |  |  |
| Dual Encoder | murcko_scaffold | dual_mse | 0.256 | 0.0338 | 0.0188 | 1.75 | 0.5229 | 0.5152 | 0.5392 | 0.5635 | 0.5639 | 0.4103 | 0.0277 | 0.4378 |
| Dual Encoder | target_family | dual_mse | 0.2508 | 0.0362 | 0.0169 | 1.6453 | 0.5162 | 0.5051 | 0.5157 | 0.5405 | 0.5488 | 0.4082 | 0.0314 | 0.4402 |
| Dual Encoder | plate_batch | dual_mse | 0.1477 | 0.0143 | -0.0121 | 3.5507 | 0.5075 | 0.5017 | 0.5218 | 0.5392 | 0.5497 | 0.3854 | 0.0481 | 0.4062 |
| Dual Encoder | cell_line | dual_mse | 0.3038 | 0.2306 | 0.1343 | 1.7467 | 0.7555 | 0.6436 | 0.749 | 0.7357 | 0.7295 | 0.0298 | 0.0298 | 0.0 |
| Dual Encoder | organ | dual_mse | 0.3244 | 0.3 | 0.1948 | 2.0183 | 0.7647 | 0.6778 | 0.7649 | 0.7482 | 0.7624 | 0.0136 | 0.0136 | 0.0 |
| Dual Encoder | naive_random_pair | dual_mse | 0.3639 | 0.3229 | 0.2441 | 1.765 | 0.8416 | 0.7538 | 0.8369 | 0.8488 | 0.8726 | 0.2529 | 0.0716 | 0.3226 |
| Dual Encoder (SHUFFLE) | cell_line_SHUFFLE | dual_mse | 0.1525 | 0.1172 | 0.0419 | 2.3143 | 0.5039 | 0.5022 | 0.5018 | 0.5016 | 0.4986 | 0.0051 | 0.0051 | 0.0 |
