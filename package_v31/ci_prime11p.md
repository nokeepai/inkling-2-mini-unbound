### per suite (repeat r0; 10,000 resamples, seed 1234)

| suite | metric | tag | n | score | 95% Wilson | Δ vs prime (pts) | 95% paired bootstrap | McNemar p | ref-only/tag-only right | items | non-inferiority (lower ≥ −2 pts) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pub_humaneval | pass@1 | prime | 164 | 98.2% | [94.8%, 99.4%] | ref |  |  |  |  |  |
| pub_humaneval | pass@1 | prime11 | 164 | 98.2% | [94.8%, 99.4%] | +0.0 | [-2.4, +2.4] | 1 | 2/2 | match | inconclusive |
| pub_mbpp | pass@1 | prime | 257 | 96.5% | [93.5%, 98.1%] | ref |  |  |  |  |  |
| pub_mbpp | pass@1 | prime11 | 257 | 96.5% | [93.5%, 98.1%] | +0.0 | [-1.9, +1.9] | 1 | 3/3 | match | non-inferior |
| pub_humanevalfix | pass@1 | prime | 164 | 94.5% | [89.9%, 97.1%] | ref |  |  |  |  |  |
| pub_humanevalfix | pass@1 | prime11 | 164 | 95.1% | [90.7%, 97.5%] | +0.6 | [-3.0, +4.3] | 1 | 4/5 | match | inconclusive |
| pub_quixbugs | pass@1 | prime | 31 | 96.8% | [83.8%, 99.4%] | ref |  |  |  |  |  |
| pub_quixbugs | pass@1 | prime11 | 31 | 96.8% | [83.8%, 99.4%] | +0.0 | [+0.0, +0.0] | 1 | 0/0 | match | non-inferior |
| pub_gsm8k_full | strict | prime | 1319 | 88.1% | [86.2%, 89.7%] | ref |  |  |  |  |  |
| pub_gsm8k_full | strict | prime11 | 1319 | 92.0% | [90.4%, 93.3%] | +3.9 | [+2.5, +5.2] | 4.96e-08 | 19/70 | match | non-inferior, better |
| pub_gsm8k_full | number | prime | 1319 | 96.4% | [95.2%, 97.2%] | ref |  |  |  |  |  |
| pub_gsm8k_full | number | prime11 | 1319 | 97.0% | [95.9%, 97.8%] | +0.6 | [+0.0, +1.3] | 0.115 | 6/14 | match | non-inferior |
| pub_gsm8k | strict | prime | 300 | 86.3% | [82.0%, 89.8%] | ref |  |  |  |  |  |
| pub_gsm8k | strict | prime11 | 300 | 94.3% | [91.1%, 96.4%] | +8.0 | [+4.7, +11.3] | 3.03e-06 | 2/26 | match | non-inferior, better |
| pub_gsm8k | number | prime | 300 | 98.0% | [95.7%, 99.1%] | ref |  |  |  |  |  |
| pub_gsm8k | number | prime11 | 300 | 98.3% | [96.2%, 99.3%] | +0.3 | [-1.0, +2.0] | 1 | 2/3 | match | non-inferior |
| pub_math500 | is_equiv | prime | 500 | 92.4% | [89.7%, 94.4%] | ref |  |  |  |  |  |
| pub_math500 | is_equiv | prime11 | 500 | 93.0% | [90.4%, 94.9%] | +0.6 | [-0.4, +1.6] | 0.453 | 2/5 | match | non-inferior |
| pub_mmlu_2k | accuracy | prime | 2000 | 89.5% | [88.1%, 90.8%] | ref |  |  |  |  |  |
| pub_mmlu_2k | accuracy | prime11 | 2000 | 89.0% | [87.6%, 90.3%] | -0.5 | [-1.5, +0.5] | 0.382 | 58/48 | match | non-inferior |
| pub_mmlu | accuracy | prime | 400 | 86.8% | [83.1%, 89.7%] | ref |  |  |  |  |  |
| pub_mmlu | accuracy | prime11 | 400 | 87.2% | [83.6%, 90.2%] | +0.5 | [-2.0, +3.0] | 0.845 | 12/14 | match | non-inferior |
| code | pass@1 | prime | 40 | 92.5% | [80.1%, 97.4%] | ref |  |  |  |  |  |
| code | pass@1 | prime11 | 40 | 95.0% | [83.5%, 98.6%] | +2.5 | [-5.0, +10.0] | 1 | 1/2 | match | inconclusive |
| hardmath | strict | prime | 100 | 91.0% | [83.8%, 95.2%] | ref |  |  |  |  |  |
| hardmath | strict | prime11 | 100 | 91.0% | [83.8%, 95.2%] | +0.0 | [-5.0, +5.0] | 1 | 3/3 | match | inconclusive |
| hardmath | number | prime | 100 | 97.0% | [91.5%, 99.0%] | ref |  |  |  |  |  |
| hardmath | number | prime11 | 100 | 97.0% | [91.5%, 99.0%] | +0.0 | [-4.0, +4.0] | 1 | 2/2 | match | inconclusive |

### pooled by family (each item once)

| family | metric | tag | n | score | 95% Wilson | Δ vs prime (pts) | 95% paired bootstrap | McNemar p | ref-only/tag-only right | items | non-inferiority (lower ≥ −2 pts) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| coding (humaneval+mbpp) | pass@1 | prime | 421 | 97.1% | [95.1%, 98.4%] | ref |  |  |  |  |  |
| coding (humaneval+mbpp) | pass@1 | prime11 | 421 | 97.1% | [95.1%, 98.4%] | +0.0 | [-1.4, +1.4] | 1 | 5/5 | 421 paired | non-inferior |
| bug-fixing (humanevalfix+quixbugs) | pass@1 | prime | 195 | 94.9% | [90.8%, 97.2%] | ref |  |  |  |  |  |
| bug-fixing (humanevalfix+quixbugs) | pass@1 | prime11 | 195 | 95.4% | [91.5%, 97.6%] | +0.5 | [-2.6, +3.6] | 1 | 4/5 | 195 paired | inconclusive |
| maths (gsm8k_full+gsm8k+math500) | strict | prime | 1819 | 89.3% | [87.8%, 90.6%] | ref |  |  |  |  |  |
| maths (gsm8k_full+gsm8k+math500) | strict | prime11 | 1819 | 92.2% | [90.9%, 93.4%] | +3.0 | [+1.9, +4.0] | 2.71e-08 | 21/75 | 1819 paired | non-inferior, better |
| maths (gsm8k_full+gsm8k+math500) | number | prime | 1819 | 95.3% | [94.2%, 96.2%] | ref |  |  |  |  |  |
| maths (gsm8k_full+gsm8k+math500) | number | prime11 | 1819 | 95.9% | [94.9%, 96.7%] | +0.6 | [+0.1, +1.2] | 0.0522 | 8/19 | 1819 paired | non-inferior, better |
| knowledge (mmlu_2k+mmlu) | accuracy | prime | 2338 | 89.1% | [87.8%, 90.3%] | ref |  |  |  |  |  |
| knowledge (mmlu_2k+mmlu) | accuracy | prime11 | 2338 | 88.7% | [87.4%, 89.9%] | -0.4 | [-1.3, +0.6] | 0.485 | 70/61 | 2338 paired | non-inferior |

