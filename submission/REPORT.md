# LAB 21 · Báo cáo (1 trang)

Nhóm: NhomTenLaNhom (Phạm Trung Kiên, Phạm Trường Chinh) · Máy: GPU NVIDIA RTX 4050 Laptop 6 GB, bf16 (train CP1–CP2) · GPU NVIDIA RTX 3050 Laptop 4 GB, bf16 (eval CP3) + CPU 12th Gen i5-12450H `llama-server` (export CP4) · Adapter: live do nhóm train (`adapters/n21-lora`)
Đường: LogiX · Model: Qwen/Qwen3-0.6B
Repo: K5-L3A-Track3-Day21-NhomTenLaNhom-LoRASFT · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: lưu cục bộ tại `adapters/n21-lora` và `out/n21-f16.gguf`, `out/n21-Q4_K_M.gguf` (chưa upload lên HF/Drive; sẽ bổ sung link chia sẻ nếu GV yêu cầu) · Công cụ AI đã dùng: Claude Code (Claude Opus 5.5) và Antigravity để lập kế hoạch/đặc tả, chạy lệnh đánh giá, đọc lỗi môi trường và soạn nháp; mọi số liệu lấy trực tiếp từ `results/`

## 1 · Mask audit
Mode `decision` (row A-0002 · decision 3/4): chỉ 37 / 1194 token (3.1%) mang loss, đúng một `<tool_call>…</tool_call><|im_end|>`; system prompt, câu người dùng, các lượt trước và mọi `<tool_response>` đều bị loại (`tool results supervised?: False`). Tool result là lời của môi trường chứ không phải của model, train lên nó là dạy model tự bịa observation; `--mode everything` đẩy số token mang loss lên 1194 (100%). Mỗi quyết định là một dòng vì render cả trajectory chỉ khớp prefix lúc inference ở 1/4 lượt (template Qwen3 chỉ thêm khối think rỗng ở lượt cuối); với cách tách này `prompt_alignment_ok = True`.

## 2 · Train
Config: r=16, α=32, target `all-linear` (dropout 0.05), lr 2e-4 cosine (warmup 10), epochs 1.0, effective batch 8 (batch 2 × accum 4), max_length 1536, seed 21, bf16 · rows: 1040 (contract `tool`) · thời gian: 13.1 phút (786.8 s, 130 step).
Dữ liệu: 1058 trajectory → 782 sau lọc `verdict.ok` → 727 sau khử trùng → 1040 dòng (mỗi quyết định một dòng); tách theo `task_id` nên chỉ task split `train` vào train (`assert_no_leak` pass, 60 task dev `tool` + 60 dev `sql` không bao giờ được train); 34,400 / 1,118,648 token mang loss (3.08%); 10,092,544 / 606,142,464 tham số train được (1.67%).
Loss giảm từ 0.6826 (step 5) xuống 0.0041 (step 130), thấp nhất 0.0008: điều này chỉ cho thấy model chép được định dạng tool-call của 1040 dòng train (loss gần 0 còn gợi ý đã thuộc lòng), không cho biết model có gọi đúng tool và ra state cuối đúng trên task dev chưa thấy hay không, nên không dùng loss để kết luận; câu đó do §3 trả lời.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = 3)

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | few | 0.28 | 13190 |
| adapted | zero | 0.98 | 3415 |
| regression: contract còn lại | base → adapted | 0.17 → 0.32 | |

Kết luận: Train LoRA SFT thắng áp đảo prompt mạnh nhất của base (`few`) trên contract `tool`: `pass^k` tăng từ `0.28` lên `0.98` (+0.70; `pass^1` từ `0.30` lên `0.99`, chỉ 1/180 lượt lỗi), đồng thời giảm 3.86× lượng token tiêu tốn mỗi lượt giải đúng (`13190 → 3415` tokens/solved) do không cần 4 ví dụ trong system prompt (`1917 → 1056` prompt tok/call). Trên contract `sql` không được train, adapted không bị regression mà còn tăng `pass^k` từ `0.17` lên `0.32` (`+0.15`, `format` tăng `0.67 → 1.00`), cho thấy kỷ luật xuất cấu trúc từ SFT hỗ trợ format SQL tốt hơn dù lỗi ngữ nghĩa truy vấn vẫn còn.

## 4 · Export
| file | MB | pass^k |
|---|---|---|
| trước export (HF) | — | 1.00 |
| n21-f16.gguf | 1198.2 | 1.00 |
| n21-Q4_K_M.gguf | 396.7 | 0.90 |

Merge LoRA và convert sang `n21-f16.gguf` không làm mất điểm nào trên 20 task dev đầu (`pass^k = 1.00`, `pass^1 = 1.00`); lượng tử hoá 4-bit xuống `n21-Q4_K_M.gguf` giảm dung lượng ~3× (còn `396.7 MB`) nhưng giảm `pass^k` từ `1.00` xuống `0.90` (`pass^1 = 0.97`, `format = 1.00`). Chat template đã được nhúng trực tiếp trong GGUF (`template_in_gguf: true`, 4,168 ký tự) và cùng tập `task_ids` được giữ nguyên.

## 5 · Điều chúng tôi chưa chắc
Phép đo mới kiểm tra trên 60 task dev mỗi contract của tập synthetic LogiX-VN (`limit=20` ở bước export GGUF do chạy `llama-server` trên CPU), với `k = 3`, `temperature = 0.7`, và một seed train duy nhất (`seed = 21`, chưa sweep `r`/`lr`). Ngoài ra, bước train chạy trên RTX 4050 6 GB (`bf16`), bước eval CP3 chạy trên RTX 3050 4 GB (`bf16`, `--batch 4`), còn bước export CP4 chạy `llama-server` trên CPU nên chưa đo lại với nhiều seed độc lập hoặc trên dữ liệu thực ngoài LogiX.
