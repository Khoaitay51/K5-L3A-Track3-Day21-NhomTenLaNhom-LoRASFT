# LAB 21 · Báo cáo (1 trang)

Nhóm: NhomTenLaNhom (Phạm Trung Kiên, Phạm Trường Chinh) · Máy: GPU NVIDIA RTX 4050 Laptop 6 GB, bf16 (train CP1–CP2) · Adapter: live do nhóm train (`adapters/n21-lora`)
Đường: LogiX · Model: Qwen/Qwen3-0.6B
Repo: K5-L3A-Track3-Day21-NhomTenLaNhom-LoRASFT · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: [điền link HF hoặc Drive] · Công cụ AI đã dùng: Claude Code (Claude Opus 5.5) để chạy lệnh, đọc lỗi môi trường và soạn nháp; số liệu lấy từ `results/`

## 1 · Mask audit
Mode `decision` (row A-0002 · decision 3/4): chỉ 37 / 1194 token (3.1%) mang loss, đúng một `<tool_call>…</tool_call><|im_end|>`; system prompt, câu người dùng, các lượt trước và mọi `<tool_response>` đều bị loại (`tool results supervised?: False`). Tool result là lời của môi trường chứ không phải của model, train lên nó là dạy model tự bịa observation; `--mode everything` đẩy số token mang loss lên 1194 (100%). Mỗi quyết định là một dòng vì render cả trajectory chỉ khớp prefix lúc inference ở 1/4 lượt (template Qwen3 chỉ thêm khối think rỗng ở lượt cuối); với cách tách này `prompt_alignment_ok = True`.

## 2 · Train
Config: r=16, α=32, target `all-linear` (dropout 0.05), lr 2e-4 cosine (warmup 10), epochs 1.0, effective batch 8 (batch 2 × accum 4), max_length 1536, seed 21, bf16 · rows: 1040 (contract `tool`) · thời gian: 13.1 phút (786.8 s, 130 step).
Dữ liệu: 1058 trajectory → 782 sau lọc `verdict.ok` → 727 sau khử trùng → 1040 dòng (mỗi quyết định một dòng); tách theo `task_id` nên chỉ task split `train` vào train (`assert_no_leak` pass, 60 task dev `tool` + 60 dev `sql` không bao giờ được train); 34,400 / 1,118,648 token mang loss (3.08%); 10,092,544 / 606,142,464 tham số train được (1.67%).
Loss giảm từ 0.6826 (step 5) xuống 0.0041 (step 130), thấp nhất 0.0008: điều này chỉ cho thấy model chép được định dạng tool-call của 1040 dòng train (loss gần 0 còn gợi ý đã thuộc lòng), không cho biết model có gọi đúng tool và ra state cuối đúng trên task dev chưa thấy hay không, nên không dùng loss để kết luận; câu đó do §3 trả lời.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = [số])

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | [điền mode] | [số] | [số] |
| adapted | zero | [số] | [số] |
| regression: contract còn lại | base → adapted | [số] → [số] | |

Kết luận: [viết: train có thắng prompt mạnh nhất không, trên contract nào, đổi lại cái gì]

## 4 · Export
| file | MB | pass^k |
|---|---|---|
| trước export (HF) | — | [số] |
| [điền file] | [số] | [số] |

[viết 1–2 câu: export có làm mất gì không? template có nằm trong GGUF không?]

## 5 · Điều chúng tôi chưa chắc
[viết: giới hạn của phép đo: số task, k, một seed, máy khác nhau …]
