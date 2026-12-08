# Kết quả bước 3

| run | contract | mode | pass^1 | pass^k | format | prompt tok/call | tok/solved | label |
|---|---|---|---|---|---|---|---|---|
| base-tool-zero | tool | zero | 0.12 | 0.07 | 1.00 | 947 | 15075 | live |
| base-tool-few | tool | few | 0.30 | 0.28 | 1.00 | 1917 | 13190 | live |
| base-sql-few | sql | few | 0.26 | 0.17 | 0.67 | 471 | 1974 | live |
| adapted-tool-zero | tool | zero | 0.99 | 0.98 | 1.00 | 1056 | 3415 | live |
| adapted-sql-few | sql | few | 0.37 | 0.32 | 1.00 | 471 | 1391 | live |

```json
{
 "trained_contract": "tool",
 "best_base_prompt": "few",
 "k": 3,
 "pass_k": {
  "base_best": 0.2833,
  "adapted": 0.9833
 },
 "tokens_per_solved": {
  "base_best": 13190,
  "adapted": 3415
 },
 "regression": {
  "contract": "sql",
  "base": 0.1667,
  "adapted": 0.3167,
  "delta": 0.15
 }
}
```
