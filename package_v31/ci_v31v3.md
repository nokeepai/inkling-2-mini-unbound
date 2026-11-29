### per suite (repeat r0; 10,000 resamples, seed 1234)

| suite | metric | tag | n | score | 95% Wilson | Δ vs v3 (pts) | 95% paired bootstrap | McNemar p | ref-only/tag-only right | items | non-inferiority (lower ≥ −2 pts) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pub_humaneval | pass@1 | v3 | 164 | 98.8% | [95.7%, 99.7%] | ref |  |  |  |  |  |
| pub_humaneval | pass@1 | v31 | 164 | 96.3% | [92.2%, 98.3%] | -2.4 | [-4.9, -0.6] | 0.125 | 4/0 | match | WORSE |
| pub_mbpp | pass@1 | v3 | 257 | 96.1% | [93.0%, 97.9%] | ref |  |  |  |  |  |
| pub_mbpp | pass@1 | v31 | 257 | 95.7% | [92.5%, 97.6%] | -0.4 | [-2.3, +1.6] | 1 | 4/3 | match | inconclusive |
| pub_humanevalfix | pass@1 | v3 | 164 | 96.3% | [92.2%, 98.3%] | ref |  |  |  |  |  |
| pub_humanevalfix | pass@1 | v31 | 164 | 96.3% | [92.2%, 98.3%] | +0.0 | [-2.4, +2.4] | 1 | 2/2 | match | inconclusive |
| pub_quixbugs | pass@1 | v3 | 31 | 90.3% | [75.1%, 96.7%] | ref |  |  |  |  |  |
| pub_quixbugs | pass@1 | v31 | 31 | 96.8% | [83.8%, 99.4%] | +6.5 | [+0.0, +16.1] | 0.5 | 0/2 | match | non-inferior |
| pub_gsm8k_full | strict | v3 | 1319 | 88.3% | [86.5%, 89.9%] | ref |  |  |  |  |  |
| pub_gsm8k_full | strict | v31 | 1319 | 91.9% | [90.3%, 93.2%] | +3.6 | [+2.3, +4.9] | 1.43e-07 | 17/64 | match | non-inferior, better |
| pub_gsm8k_full | number | v3 | 1319 | 96.7% | [95.6%, 97.6%] | ref |  |  |  |  |  |
| pub_gsm8k_full | number | v31 | 1319 | 96.7% | [95.6%, 97.5%] | -0.1 | [-0.8, +0.7] | 1 | 12/11 | match | non-inferior |
| pub_gsm8k | strict | v3 | 300 | 88.0% | [83.8%, 91.2%] | ref |  |  |  |  |  |
| pub_gsm8k | strict | v31 | 300 | 93.7% | [90.3%, 95.9%] | +5.7 | [+2.7, +9.0] | 0.000911 | 4/21 | match | non-inferior, better |
| pub_gsm8k | number | v3 | 300 | 97.7% | [95.3%, 98.9%] | ref |  |  |  |  |  |
| pub_gsm8k | number | v31 | 300 | 97.0% | [94.4%, 98.4%] | -0.7 | [-2.3, +1.0] | 0.688 | 4/2 | match | inconclusive |
| pub_math500 | is_equiv | v3 | 500 | 93.2% | [90.6%, 95.1%] | ref |  |  |  |  |  |
| pub_math500 | is_equiv | v31 | 500 | 93.4% | [90.9%, 95.3%] | +0.2 | [-0.8, +1.2] | 1 | 3/4 | match | non-inferior |
| pub_mmlu_2k | accuracy | v3 | 2000 | 87.2% | [85.6%, 88.5%] | ref |  |  |  |  |  |
| pub_mmlu_2k | accuracy | v31 | 2000 | 87.5% | [86.0%, 88.9%] | +0.4 | [-0.7, +1.5] | 0.516 | 54/62 | match | non-inferior |
| pub_mmlu | accuracy | v3 | 400 | 87.0% | [83.3%, 89.9%] | ref |  |  |  |  |  |
| pub_mmlu | accuracy | v31 | 400 | 85.8% | [82.0%, 88.8%] | -1.2 | [-3.2, +0.8] | 0.332 | 11/6 | match | inconclusive |
| code | pass@1 | v3 | 40 | 90.0% | [76.9%, 96.0%] | ref |  |  |  |  |  |
| code | pass@1 | v31 | 40 | 90.0% | [76.9%, 96.0%] | +0.0 | [-7.5, +7.5] | 1 | 1/1 | match | inconclusive |
| hardmath | strict | v3 | 100 | 89.0% | [81.4%, 93.7%] | ref |  |  |  |  |  |
| hardmath | strict | v31 | 100 | 91.0% | [83.8%, 95.2%] | +2.0 | [-3.0, +7.0] | 0.727 | 3/5 | match | inconclusive |
| hardmath | number | v3 | 100 | 97.0% | [91.5%, 99.0%] | ref |  |  |  |  |  |
| hardmath | number | v31 | 100 | 98.0% | [93.0%, 99.4%] | +1.0 | [-2.0, +4.0] | 1 | 1/2 | match | non-inferior |

### pooled by family (each item once)

| family | metric | tag | n | score | 95% Wilson | Δ vs v3 (pts) | 95% paired bootstrap | McNemar p | ref-only/tag-only right | items | non-inferiority (lower ≥ −2 pts) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| coding (humaneval+mbpp) | pass@1 | v3 | 421 | 97.1% | [95.1%, 98.4%] | ref |  |  |  |  |  |
| coding (humaneval+mbpp) | pass@1 | v31 | 421 | 96.0% | [93.6%, 97.5%] | -1.2 | [-2.9, +0.2] | 0.227 | 8/3 | 421 paired | inconclusive |
| bug-fixing (humanevalfix+quixbugs) | pass@1 | v3 | 195 | 95.4% | [91.5%, 97.6%] | ref |  |  |  |  |  |
| bug-fixing (humanevalfix+quixbugs) | pass@1 | v31 | 195 | 96.4% | [92.8%, 98.3%] | +1.0 | [-1.5, +3.6] | 0.688 | 2/4 | 195 paired | non-inferior |
| maths (gsm8k_full+gsm8k+math500) | strict | v3 | 1819 | 89.7% | [88.2%, 91.0%] | ref |  |  |  |  |  |
| maths (gsm8k_full+gsm8k+math500) | strict | v31 | 1819 | 92.3% | [91.0%, 93.4%] | +2.6 | [+1.6, +3.7] | 2.77e-07 | 20/68 | 1819 paired | non-inferior, better |
| maths (gsm8k_full+gsm8k+math500) | number | v3 | 1819 | 95.8% | [94.7%, 96.6%] | ref |  |  |  |  |  |
| maths (gsm8k_full+gsm8k+math500) | number | v31 | 1819 | 95.8% | [94.7%, 96.6%] | +0.0 | [-0.6, +0.6] | 1 | 15/15 | 1819 paired | non-inferior |
| knowledge (mmlu_2k+mmlu) | accuracy | v3 | 2338 | 87.0% | [85.6%, 88.3%] | ref |  |  |  |  |  |
| knowledge (mmlu_2k+mmlu) | accuracy | v31 | 2338 | 87.2% | [85.8%, 88.5%] | +0.2 | [-0.8, +1.2] | 0.794 | 64/68 | 2338 paired | non-inferior |

