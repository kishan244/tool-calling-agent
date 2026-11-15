Model: `claude-haiku-4-5-20251001` · 44 questions

| Setup | Correct | Accuracy (95% range) | arithmetic | change | compare | keyword | lookup | not_covered | rank | Made-up answers | Avg model calls | Tokens in / out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Model alone | 7/44 | **15.9%** (8–29%) | 3/3 | 0/8 | 0/8 | 0/6 | 0/8 | 4/5 | 0/6 | 1/5 | 1.0 | 4,423 / 11,745 |
| First version (web search + calculator) | 8/44 | **18.2%** (10–32%) | 3/3 | 0/8 | 0/8 | 0/6 | 0/8 | 5/5 | 0/6 | 0/5 | 3.3 | 184,585 / 20,732 |
| Analyst agent (filing tools) | 43/44 | **97.7%** (88–100%) | 2/3 | 8/8 | 8/8 | 6/6 | 8/8 | 5/5 | 6/6 | 0/5 | 2.18 | 189,060 / 8,575 |
