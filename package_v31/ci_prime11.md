### per suite (repeat r0; 10,000 resamples, seed 1234)

| suite | metric | tag | n | score | 95% Wilson | Δ vs stock (pts) | 95% paired bootstrap | McNemar p | ref-only/tag-only right | items | non-inferiority (lower ≥ −2 pts) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pub_humaneval | pass@1 | stock | 164 | 99.4% | [96.6%, 99.9%] | ref |  |  |  |  |  |
| pub_humaneval | pass@1 | prime11 | 164 | 98.2% | [94.8%, 99.4%] | -1.2 | [-3.0, +0.0] | 0.5 | 2/0 | match | inconclusive |
| pub_mbpp | pass@1 | stock | 257 | 96.9% | [94.0%, 98.4%] | ref |  |  |  |  |  |
| pub_mbpp | pass@1 | prime11 | 257 | 96.5% | [93.5%, 98.1%] | -0.4 | [-2.3, +1.6] | 1 | 4/3 | match | inconclusive |
| pub_humanevalfix | pass@1 | stock | 164 | 96.3% | [92.2%, 98.3%] | ref |  |  |  |  |  |
| pub_humanevalfix | pass@1 | prime11 | 164 | 95.1% | [90.7%, 97.5%] | -1.2 | [-4.3, +1.8] | 0.688 | 4/2 | match | inconclusive |
| pub_quixbugs | pass@1 | stock | 31 | 96.8% | [83.8%, 99.4%] | ref |  |  |  |  |  |
| pub_quixbugs | pass@1 | prime11 | 31 | 96.8% | [83.8%, 99.4%] | +0.0 | [-9.7, +9.7] | 1 | 1/1 | match | inconclusive |
| pub_gsm8k_full | strict | stock | 1319 | 67.1% | [64.5%, 69.6%] | ref |  |  |  |  |  |
| pub_gsm8k_full | strict | prime11 | 1319 | 92.0% | [90.4%, 93.3%] | +24.9 | [+22.4, +27.3] | 2.33e-89 | 7/335 | match | non-inferior, better |
| pub_gsm8k_full | number | stock | 1319 | 96.3% | [95.1%, 97.2%] | ref |  |  |  |  |  |
| pub_gsm8k_full | number | prime11 | 1319 | 97.0% | [95.9%, 97.8%] | +0.7 | [-0.1, +1.4] | 0.108 | 8/17 | match | non-inferior |
| pub_gsm8k | strict | stock | 300 | 68.0% | [62.5%, 73.0%] | ref |  |  |  |  |  |
| pub_gsm8k | strict | prime11 | 300 | 94.3% | [91.1%, 96.4%] | +26.3 | [+21.3, +31.3] | 6.78e-23 | 1/80 | match | non-inferior, better |
| pub_gsm8k | number | stock | 300 | 96.7% | [94.0%, 98.2%] | ref |  |  |  |  |  |
| pub_gsm8k | number | prime11 | 300 | 98.3% | [96.2%, 99.3%] | +1.7 | [+0.0, +3.3] | 0.125 | 1/6 | match | non-inferior |
| pub_math500 | is_equiv | stock | 500 | 92.6% | [90.0%, 94.6%] | ref |  |  |  |  |  |
| pub_math500 | is_equiv | prime11 | 500 | 93.0% | [90.4%, 94.9%] | +0.4 | [-1.0, +1.8] | 0.774 | 5/7 | match | non-inferior |
| pub_mmlu_2k | accuracy | stock | 2000 | 89.6% | [88.2%, 90.9%] | ref |  |  |  |  |  |
| pub_mmlu_2k | accuracy | prime11 | 2000 | 89.0% | [87.6%, 90.3%] | -0.6 | [-1.7, +0.4] | 0.311 | 65/53 | match | non-inferior |
| pub_mmlu | accuracy | stock | 400 | 87.2% | [83.6%, 90.2%] | ref |  |  |  |  |  |
| pub_mmlu | accuracy | prime11 | 400 | 87.2% | [83.6%, 90.2%] | +0.0 | [-2.2, +2.2] | 1 | 11/11 | match | inconclusive |
| code | pass@1 | stock | 40 | 95.0% | [83.5%, 98.6%] | ref |  |  |  |  |  |
| code | pass@1 | prime11 | 40 | 95.0% | [83.5%, 98.6%] | +0.0 | [+0.0, +0.0] | 1 | 0/0 | match | non-inferior |
| hardmath | strict | stock | 100 | 73.0% | [63.6%, 80.7%] | ref |  |  |  |  |  |
| hardmath | strict | prime11 | 100 | 91.0% | [83.8%, 95.2%] | +18.0 | [+11.0, +26.0] | 7.63e-06 | 0/18 | match | non-inferior, better |
| hardmath | number | stock | 100 | 94.0% | [87.5%, 97.2%] | ref |  |  |  |  |  |
| hardmath | number | prime11 | 100 | 97.0% | [91.5%, 99.0%] | +3.0 | [+0.0, +7.0] | 0.25 | 0/3 | match | non-inferior |

### pooled by family (each item once)

| family | metric | tag | n | score | 95% Wilson | Δ vs stock (pts) | 95% paired bootstrap | McNemar p | ref-only/tag-only right | items | non-inferiority (lower ≥ −2 pts) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| coding (humaneval+mbpp) | pass@1 | stock | 421 | 97.9% | [96.0%, 98.9%] | ref |  |  |  |  |  |
| coding (humaneval+mbpp) | pass@1 | prime11 | 421 | 97.1% | [95.1%, 98.4%] | -0.7 | [-2.1, +0.7] | 0.508 | 6/3 | 421 paired | inconclusive |
| bug-fixing (humanevalfix+quixbugs) | pass@1 | stock | 195 | 96.4% | [92.8%, 98.3%] | ref |  |  |  |  |  |
| bug-fixing (humanevalfix+quixbugs) | pass@1 | prime11 | 195 | 95.4% | [91.5%, 97.6%] | -1.0 | [-4.1, +1.5] | 0.727 | 5/3 | 195 paired | inconclusive |
| maths (gsm8k_full+gsm8k+math500) | strict | stock | 1819 | 74.1% | [72.0%, 76.1%] | ref |  |  |  |  |  |
| maths (gsm8k_full+gsm8k+math500) | strict | prime11 | 1819 | 92.2% | [90.9%, 93.4%] | +18.1 | [+16.3, +20.0] | 3.78e-85 | 12/342 | 1819 paired | non-inferior, better |
| maths (gsm8k_full+gsm8k+math500) | number | stock | 1819 | 95.3% | [94.2%, 96.2%] | ref |  |  |  |  |  |
| maths (gsm8k_full+gsm8k+math500) | number | prime11 | 1819 | 95.9% | [94.9%, 96.7%] | +0.6 | [-0.1, +1.3] | 0.0989 | 13/24 | 1819 paired | non-inferior |
| knowledge (mmlu_2k+mmlu) | accuracy | stock | 2338 | 89.3% | [88.0%, 90.5%] | ref |  |  |  |  |  |
| knowledge (mmlu_2k+mmlu) | accuracy | prime11 | 2338 | 88.7% | [87.4%, 89.9%] | -0.6 | [-1.6, +0.4] | 0.268 | 76/62 | 2338 paired | non-inferior |

