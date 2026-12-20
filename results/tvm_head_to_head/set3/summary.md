| Task | MS-2000 final ms, mean of 3 seeds [best] | v1 ms (ratio vs MS mean) | v2 ms (ratio vs MS mean) | v3 ms (ratio vs MS mean) |
|---|---|---|---|---|
| r18_s2_3x3_56x64to128 | 0.0666 [0.0652] | 0.0806 (0.826x) | 0.0684 (0.974x) | 0.0660 (1.010x) |
| vit_qk_12x197x197x64 (dev) | 0.2749 [0.1813] | 0.5279 (0.521x) | 0.5318 (0.517x) | 0.0717 (3.836x) |
| vit_qkvo_197x768x768 | 0.1329 [0.1325] | 0.1923 (0.691x) | 0.2377 (0.559x) | 0.1430 (0.930x) |
| r18_s2_3x3_28x128to256 | 0.0661 [0.0651] | 0.0892 (0.741x) | 0.0701 (0.943x) | 0.0691 (0.957x) |
| vit_ffn1_197x3072x768 | 0.5206 [0.5186] | 0.6787 (0.767x) | 0.8254 (0.631x) | 0.5711 (0.912x) |
| vit_pv_12x197x64x197 | 0.0665 [0.0665] | 0.0678 (0.982x) | 0.0712 (0.935x) | 0.0517 (1.288x) |
| r18_s2_3x3_14x256to512 | 0.0693 [0.0689] | 0.0946 (0.733x) | 0.0751 (0.923x) | 0.0762 (0.910x) |
| vit_ffn2_197x768x3072 | 0.5686 [0.5499] | 0.7273 (0.782x) | 1.0909 (0.521x) | 0.5819 (0.977x) |

- v1, held out (n=7): geomean 0.784x vs MS mean, 0.775x vs best MS seed, wins 0, worst 0.691x
- v2, held out (n=7): geomean 0.759x vs MS mean, 0.750x vs best MS seed, wins 0, worst 0.521x
- v3, held out (n=7): geomean 0.991x vs MS mean, 0.979x vs best MS seed, wins 2, worst 0.910x
