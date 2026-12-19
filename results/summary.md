| 指标 | 基准模型 (MHA) | 变体模型 (GQA) | 变体−基准 |
|---|---|---|---|
| 实际模型参数量 | 91686016 | 83821696 | -7864320 |
| 训练 token 数 | 5000000000 | 5000000000 | 0 |
| 训练卡时 (h) | 8.7000 | 6.2000 | -2.5000 |
| 训练吞吐 tokens/s | 146343.0000 | 173350.0000 | 27007.0000 |
| FineWeb2 dev BPB ↓ | 1.3199 | 1.3393 | 0.0194 |
| FineWeb2 test BPB ↓ | 1.4550 | 1.4771 | 0.0221 |
| Wikipedia dev BPB ↓ | 1.2530 | 1.2697 | 0.0167 |
| Wikipedia test BPB ↓ | 1.3034 | 1.3201 | 0.0167 |
| dev BPB 均值 ↓ | 1.2865 | 1.3045 | 0.0181 |
| test BPB 均值 ↓ | 1.3792 | 1.3986 | 0.0194 |
| CLUE 平均准确率 ↑ | 0.3602 | 0.3675 | 0.0073 |
| FewCLUE 九项平均准确率 ↑ | 0.4376 | 0.4342 | -0.0034 |
| ZhoBLiMP 总体准确率 ↑ | 0.8384 | 0.8232 | -0.0151 |
| clue/cmrc2018 EM ↑ | 0.0000 | 0.0000 | 0.0000 |
| clue/cmrc2018 F1 ↑ | 0.0912 | 0.0780 | -0.0132 |
| clue/drcd EM ↑ | 0.0000 | 0.0000 | 0.0000 |
| clue/drcd F1 ↑ | 0.0494 | 0.0336 | -0.0158 |

## ZhoBLiMP 分现象准确率
| 现象 | n | 基准 acc | 变体 acc | 变体−基准 |
|---|---|---|---|---|
| BA | 3900 | 0.9282 | 0.8938 | -0.0344 |
| anaphor | 1800 | 0.4594 | 0.4856 | 0.0261 |
| argument_structure | 2100 | 0.8619 | 0.8343 | -0.0276 |
| classifier | 900 | 0.8122 | 0.7311 | -0.0811 |
| control_raising | 1200 | 0.9117 | 0.8558 | -0.0558 |
| ellipsis | 900 | 0.3989 | 0.4156 | 0.0167 |
| fci_licensing | 1500 | 0.9840 | 0.9733 | -0.0107 |
| nominal_expression | 3300 | 0.9421 | 0.9036 | -0.0385 |
| npi_licensing | 2700 | 0.7478 | 0.6648 | -0.0830 |
| passive | 3600 | 0.6614 | 0.7206 | 0.0592 |
| quantifiers | 600 | 0.5283 | 0.5583 | 0.0300 |
| question | 6300 | 0.9117 | 0.9006 | -0.0111 |
| relativization | 1200 | 0.9233 | 0.9583 | 0.0350 |
| topicalization | 1200 | 0.9233 | 0.8542 | -0.0692 |
| verb_phrase | 4200 | 0.9464 | 0.9419 | -0.0045 |

CLUE 子任务	clue/afqmc	0.6900
CLUE 子任务	clue/tnews	0.3548
CLUE 子任务	clue/iflytek	0.1897
CLUE 子任务	clue/ocnli	0.3061
CLUE 子任务	clue/cluewsc2020	0.4474
CLUE 子任务	clue/csl	0.5000
CLUE 子任务	clue/cmnli	0.3358
CLUE 子任务	clue/chid	0.0311
CLUE 子任务	clue/c3	0.3868
CLUE 子任务(变体)	clue/afqmc	0.6902
CLUE 子任务(变体)	clue/tnews	0.3740
CLUE 子任务(变体)	clue/iflytek	0.1820
CLUE 子任务(变体)	clue/ocnli	0.3031
CLUE 子任务(变体)	clue/cluewsc2020	0.5066
CLUE 子任务(变体)	clue/csl	0.5000
CLUE 子任务(变体)	clue/cmnli	0.3411
CLUE 子任务(变体)	clue/chid	0.0305
CLUE 子任务(变体)	clue/c3	0.3800
FewCLUE 子任务	fewclue/chid	0.5180
FewCLUE 子任务	fewclue/eprstmt	0.7164
FewCLUE 子任务	fewclue/bustm	0.4746
FewCLUE 子任务	fewclue/ocnli	0.3337
FewCLUE 子任务	fewclue/csldcp	0.2752
FewCLUE 子任务	fewclue/tnews	0.4144
FewCLUE 子任务	fewclue/iflytek	0.2247
FewCLUE 子任务	fewclue/cluewsc	0.4816
FewCLUE 子任务	fewclue/csl	0.5000
FewCLUE 子任务(变体)	fewclue/chid	0.4895
FewCLUE 子任务(变体)	fewclue/eprstmt	0.6918
FewCLUE 子任务(变体)	fewclue/bustm	0.4989
FewCLUE 子任务(变体)	fewclue/ocnli	0.3290
FewCLUE 子任务(变体)	fewclue/csldcp	0.2595
FewCLUE 子任务(变体)	fewclue/tnews	0.4214
FewCLUE 子任务(变体)	fewclue/iflytek	0.2201
FewCLUE 子任务(变体)	fewclue/cluewsc	0.4980
FewCLUE 子任务(变体)	fewclue/csl	0.5000
ZhoBLiMP 总体	zhoblimp	0.8384
ZhoBLiMP 总体(变体)	zhoblimp	0.8232
