### per suite (repeat r0; 10,000 resamples, seed 1234)

| suite | metric | tag | n | score | 95% Wilson | Δ vs v21 (pts) | 95% paired bootstrap | McNemar p | ref-only/tag-only right | items | non-inferiority (lower ≥ −2 pts) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pub_humaneval | pass@1 | v21 | 164 | 98.2% | [94.8%, 99.4%] | ref |  |  |  |  |  |
| pub_humaneval | pass@1 | v31 | 164 | 96.3% | [92.2%, 98.3%] | -1.8 | [-4.9, +1.2] | 0.453 | 5/2 | match | inconclusive |
| pub_mbpp | pass@1 | v21 | 257 | 97.7% | [95.0%, 98.9%] | ref |  |  |  |  |  |
| pub_mbpp | pass@1 | v31 | 257 | 95.7% | [92.5%, 97.6%] | -1.9 | [-3.9, +0.0] | 0.125 | 6/1 | match | inconclusive |
| pub_humanevalfix | pass@1 | v21 | 164 | 95.7% | [91.5%, 97.9%] | ref |  |  |  |  |  |
| pub_humanevalfix | pass@1 | v31 | 164 | 96.3% | [92.2%, 98.3%] | +0.6 | [-2.4, +3.7] | 1 | 3/4 | match | inconclusive |
| pub_quixbugs | pass@1 | v21 | 31 | 96.8% | [83.8%, 99.4%] | ref |  |  |  |  |  |
| pub_quixbugs | pass@1 | v31 | 31 | 96.8% | [83.8%, 99.4%] | +0.0 | [-9.7, +9.7] | 1 | 1/1 | match | inconclusive |
| pub_gsm8k_full | strict | v21 | 1319 | 71.9% | [69.4%, 74.2%] | ref |  |  |  |  |  |
| pub_gsm8k_full | strict | v31 | 1319 | 91.9% | [90.3%, 93.2%] | +20.0 | [+17.7, +22.3] | 7.24e-65 | 14/278 | match | non-inferior, better |
| pub_gsm8k_full | number | v21 | 1319 | 96.7% | [95.6%, 97.5%] | ref |  |  |  |  |  |
| pub_gsm8k_full | number | v31 | 1319 | 96.7% | [95.6%, 97.5%] | +0.0 | [-0.7, +0.7] | 1 | 10/10 | match | non-inferior |
| pub_gsm8k | strict | v21 | 300 | 68.0% | [62.5%, 73.0%] | ref |  |  |  |  |  |
| pub_gsm8k | strict | v31 | 300 | 93.7% | [90.3%, 95.9%] | +25.7 | [+20.7, +31.0] | 2.75e-21 | 2/79 | match | non-inferior, better |
| pub_gsm8k | number | v21 | 300 | 97.3% | [94.8%, 98.6%] | ref |  |  |  |  |  |
| pub_gsm8k | number | v31 | 300 | 97.0% | [94.4%, 98.4%] | -0.3 | [-2.0, +1.0] | 1 | 3/2 | match | non-inferior |
| pub_math500 | is_equiv | v21 | 500 | 92.2% | [89.5%, 94.2%] | ref |  |  |  |  |  |
| pub_math500 | is_equiv | v31 | 500 | 93.4% | [90.9%, 95.3%] | +1.2 | [+0.0, +2.6] | 0.146 | 3/9 | match | non-inferior |
| pub_mmlu_2k | accuracy | v21 | 2000 | 87.6% | [86.1%, 89.0%] | ref |  |  |  |  |  |
| pub_mmlu_2k | accuracy | v31 | 2000 | 87.5% | [86.0%, 88.9%] | -0.1 | [-1.1, +0.9] | 0.925 | 58/56 | match | non-inferior |
| pub_mmlu | accuracy | v21 | 400 | 87.0% | [83.3%, 89.9%] | ref |  |  |  |  |  |
| pub_mmlu | accuracy | v31 | 400 | 85.8% | [82.0%, 88.8%] | -1.2 | [-3.8, +1.2] | 0.442 | 16/11 | match | inconclusive |
| code | pass@1 | v21 | 40 | 90.0% | [76.9%, 96.0%] | ref |  |  |  |  |  |
| code | pass@1 | v31 | 40 | 90.0% | [76.9%, 96.0%] | +0.0 | [+0.0, +0.0] | 1 | 0/0 | match | non-inferior |
| hardmath | strict | v21 | 100 | 76.0% | [66.8%, 83.3%] | ref |  |  |  |  |  |
| hardmath | strict | v31 | 100 | 91.0% | [83.8%, 95.2%] | +15.0 | [+8.0, +22.0] | 6.1e-05 | 0/15 | match | non-inferior, better |
| hardmath | number | v21 | 100 | 97.0% | [91.5%, 99.0%] | ref |  |  |  |  |  |
| hardmath | number | v31 | 100 | 98.0% | [93.0%, 99.4%] | +1.0 | [+0.0, +3.0] | 1 | 0/1 | match | non-inferior |

### pooled by family (each item once)

| family | metric | tag | n | score | 95% Wilson | Δ vs v21 (pts) | 95% paired bootstrap | McNemar p | ref-only/tag-only right | items | non-inferiority (lower ≥ −2 pts) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| coding (humaneval+mbpp) | pass@1 | v21 | 421 | 97.9% | [96.0%, 98.9%] | ref |  |  |  |  |  |
| coding (humaneval+mbpp) | pass@1 | v31 | 421 | 96.0% | [93.6%, 97.5%] | -1.9 | [-3.6, -0.2] | 0.0574 | 11/3 | 421 paired | WORSE |
| bug-fixing (humanevalfix+quixbugs) | pass@1 | v21 | 195 | 95.9% | [92.1%, 97.9%] | ref |  |  |  |  |  |
| bug-fixing (humanevalfix+quixbugs) | pass@1 | v31 | 195 | 96.4% | [92.8%, 98.3%] | +0.5 | [-2.6, +3.6] | 1 | 4/5 | 195 paired | inconclusive |
| maths (gsm8k_full+gsm8k+math500) | strict | v21 | 1819 | 77.5% | [75.5%, 79.3%] | ref |  |  |  |  |  |
| maths (gsm8k_full+gsm8k+math500) | strict | v31 | 1819 | 92.3% | [91.0%, 93.4%] | +14.8 | [+13.1, +16.6] | 1.88e-64 | 17/287 | 1819 paired | non-inferior, better |
| maths (gsm8k_full+gsm8k+math500) | number | v21 | 1819 | 95.4% | [94.4%, 96.3%] | ref |  |  |  |  |  |
| maths (gsm8k_full+gsm8k+math500) | number | v31 | 1819 | 95.8% | [94.7%, 96.6%] | +0.3 | [-0.3, +0.9] | 0.377 | 13/19 | 1819 paired | non-inferior |
| knowledge (mmlu_2k+mmlu) | accuracy | v21 | 2338 | 87.5% | [86.1%, 88.7%] | ref |  |  |  |  |  |
| knowledge (mmlu_2k+mmlu) | accuracy | v31 | 2338 | 87.2% | [85.8%, 88.5%] | -0.3 | [-1.2, +0.7] | 0.673 | 73/67 | 2338 paired | non-inferior |

