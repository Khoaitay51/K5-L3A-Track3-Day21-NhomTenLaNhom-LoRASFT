# SPEC · LAB 21 · LoRA SFT (`NhomTenLaNhom`)

Tài liệu đặc tả kỹ thuật chi tiết để **Agent 1** và **Agent 2** thực thi độc lập, tái lập được và khớp 100% với `verify.py` và `RUBRIC.md`.

---

## 1. Bất biến dùng chung (Shared Invariants)

- **Base model:** `Qwen/Qwen3-0.6B`
- **Dữ liệu LogiX có sẵn (`data/`):**
  - `data/tasks.jsonl`: 840 task (420 `tool` + 420 `sql`; mỗi contract có 360 `train` / 60 `dev`).
  - `data/trajectories.jsonl`: 1,058 trajectory trên tập `train` → sau lọc `verdict.ok` còn 782 (399 `tool`, 383 `sql`) → sau khử trùng còn 727 → tách mỗi quyết định thành 1 row được 1,040 row `tool` và 367 row `sql`.
- **Ràng buộc dữ liệu & mask:**
  1. `assert_no_leak(rows, tasks)` bắt buộc pass: không có bất kỳ `task_id` nào thuộc `dev` lọt vào tập train.
  2. Loss chỉ tính trên quyết định cuối (`mask_mode="decision"`): `<tool_call>…</tool_call><|im_end|>` (hoặc câu trả lời cuối `<|im_end|>`). Tuyệt đối không tính loss trên `<tool_response>`.
  3. Prompt lúc inference (`add_generation_prompt=True`) phải là prefix chính xác của text lúc train (`prompt_alignment_ok == True`).
- **Ràng buộc đánh giá (`3_compare.py` & `4_export.py`):**
  - Base và adapted phải chấm trên **cùng tập `task_ids`** và **cùng `k = 3`**, `temperature = 0.7`.
  - Baseline của base là prompt tốt nhất giữa `zero` và `few` (thêm `--many` nếu chạy).
  - Bắt buộc đo regression trên contract không train (`sql`).
  - Nhãn `label` trong `results/*.json` phải trung thực: `live` nếu nhóm tự train adapter, `recorded` nếu dùng adapter của GV.
  - Mọi số `pass_k` ghi vào `submission/REPORT.md` phải khớp format `f"{val:.2f}"` của `results/compare.json` (theo kiểm tra của `verify.py`).

---

## 2. Đặc tả Phần 1 — Agent 1 (Setup + CP1 + CP2)

### 2.1. Thiết lập môi trường & Kiểm thử (`Step 0`)
- Tạo virtual environment cục bộ `.venv` (đã được ignore bởi `.gitignore` theo pattern `.venv*/`):
  ```bash
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
  ```
- Kiểm tra PyTorch + CUDA nhận đúng GPU RTX 4050 Laptop (`compute capability 8.9`, `bf16` supported). Trên Windows dùng `.venv/Scripts/python` và cài torch bản CUDA (`--index-url https://download.pytorch.org/whl/cu128`):
  ```bash
  .venv/bin/python -c "import torch, transformers, peft; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
  ```
- Tải trước model/tokenizer `Qwen/Qwen3-0.6B` vào HF cache (nếu chưa có) và chạy toàn bộ 43 unit test:
  ```bash
  .venv/bin/python -m pytest -q tests
  ```
- **Điều kiện nghiệm thu:** `43 passed` (0 failed, 0 skipped).
- **Ghi chú môi trường thực tế của Agent 1 (Windows 11):** Windows Application Control chặn DLL `_regex` trong `.venv` mới tạo, nên Agent 1 chạy bằng Python 3.12 hệ thống (torch `2.11.0+cu128` cài từ wheel `download.pytorch.org`, transformers `5.26.0`, peft `0.22.0`). Gói `kernels` cũng bị chặn nên đã gỡ, và mọi lệnh load model chạy với biến môi trường `USE_HUB_KERNELS=NO` (cờ chính thức của transformers 5.x để tắt hub kernels; không đổi kết quả số học).

### 2.2. CP1 · Mask Audit (`steps/1_mask_audit.py`)
- Chạy `--mode everything` trước để quan sát số token và kiểm chứng `tool results supervised?: True` khi không mask:
  ```bash
  .venv/bin/python steps/1_mask_audit.py --mode everything
  ```
- Chạy lại chế độ mặc định (`--mode decision`) **sau cùng** để `results/mask_audit.json` lưu kết quả của mode `decision` và sinh `submission/mask_audit.md`:
  ```bash
  .venv/bin/python steps/1_mask_audit.py
  ```
- Kiểm tra các assertion trong output:
  - `tool results supervised?: False`
  - `supervised text ends with <|im_end|>: True`
  - `eval prompt is a prefix of the training text: True`
  - `whole-trajectory render: turns whose inference prompt is a prefix: 1/4`
- Hoàn thiện `submission/mask_audit.md`:
  - Xoá dòng đầu chứa `<!-- auto -->`.
  - Viết 3–5 câu nhận xét ở mục `## Nhận xét của bạn` dựa đúng vào số token trong `results/mask_audit.json`, giải thích rõ:
    1. Tỉ lệ và phần được tính loss (chỉ `<tool_call>…</tool_call><|im_end|>`).
    2. Vì sao `<tool_response>` phải bị loại khỏi loss (tránh dạy model tự bịa observation từ môi trường).
    3. Hậu quả khi dùng `--mode everything` (loss lan sang system/user/tool response).
    4. Vì sao phải tách mỗi quyết định một dòng với Qwen3 (template chỉ chèn `<think>\n\n</think>\n\n` ở lượt cuối, nên render cả trajectory chỉ khớp prefix ở `1/4` lượt).

### 2.3. CP2 · Data + Train LoRA SFT (`steps/2_train.py`)
- **Smoke run** (32 dòng) kiểm tra pipeline và VRAM trước khi chạy full:
  ```bash
  .venv/bin/python steps/2_train.py --smoke --batch 1
  ```
  - Kiểm tra tồn tại `adapters/n21-lora-smoke/adapter_config.json` và không lỗi OOM.
- **Full run** trên Contract A (`tool`), cấu hình chuẩn của lab (`r=16`, `α=32`, `all-linear`, `lr=2e-4`, `epochs=1.0`, `effective_batch=8`), chỉ thay `--batch 1` (`accum=8`) để vừa 6 GB VRAM của laptop:
  ```bash
  .venv/bin/python steps/2_train.py --batch 1
  ```
- Lưu bản sao metadata để commit vào git:
  ```bash
  cp adapters/n21-lora/train_meta.json results/train_meta.json
  ```
- **Điều kiện nghiệm thu:**
  - `adapters/n21-lora/adapter_config.json`, `adapter_model.safetensors`, `train_meta.json` tồn tại.
  - `results/train_meta.json` ghi nhận `dataset.rows == 1040`, `config.r == 16`, `config.alpha == 32`, `config.lr == 0.0002`, `config.target_modules == "all-linear"`.

### 2.4. Cập nhật tài liệu Phần 1
- `submission/REPORT.md`: điền header (trừ `Link adapter / GGUF`), `## 1 · Mask audit`, và `## 2 · Train` bằng đúng số thực đo từ `results/mask_audit.json` và `results/train_meta.json`. Giữ nguyên các ô `[điền …]` / `[số]` ở `§3`, `§4`, `§5`.
- `TEAM.md`: điền tên nhóm `NhomTenLaNhom`, lớp `L3A`, repo `K5-L3A-Track3-Day21-NhomTenLaNhom-LoRASFT`, dòng 1 (`Phạm Trung Kiên`, `2A202603479`) và mục `## PhamTrungKien-2A202603479` (`50%`).
- Chạy `.venv/bin/python verify.py` để xác nhận 2 dòng kiểm tra CP1 đạt `PASS` và adapter `adapters/n21-lora` được nhận diện.

---

## 3. Giao thức bàn giao (Handoff Agent 1 → Agent 2)

| Hạng mục | Vị trí | Trạng thái sau Phần 1 |
|---|---|---|
| Kế hoạch & Đặc tả | `PLAN.md`, `SPEC.md` | Committed |
| Thành viên Phần 1 | `TEAM.md` | Committed (chờ Agent 2 điền Phần 2 + cột LMS) |
| CP1 Audit | `submission/mask_audit.md`, `results/mask_audit.json` | Committed, `verify.py` PASS phần 1 |
| CP2 Metadata | `results/train_meta.json` | Committed |
| Báo cáo một phần | `submission/REPORT.md` (header, §1, §2) | Committed |
| Adapter weights (gitignored) | `adapters/n21-lora/` | Cần có tại local hoặc tải về từ link chia sẻ của Agent 1 |

---

## 4. Đặc tả Phần 2 — Agent 2 (CP3 + CP4 + Report + Bonus)

### 4.1. CP3 · So sánh Base vs Adapted & Regression (`steps/3_compare.py`)
- Đảm bảo `adapters/n21-lora/` đã có mặt tại đúng đường dẫn.
- Chạy lệnh so sánh trên toàn bộ dev set (60 task `tool` + 60 task `sql`, `k=3`). Trên GPU 4 GB nên dùng `--batch 4` (trên Colab T4 giữ `--batch 16`; chỉ thêm `--limit 20` nếu máy quá chậm và phải ghi rõ vào `REPORT.md §5`):
  ```bash
  .venv/bin/python steps/3_compare.py --adapter adapters/n21-lora --batch 4
  ```
  - Tuỳ chọn thêm `--many` nếu muốn kiểm tra thêm many-shot cho base (chú ý context dài hơn, có thể giảm `--batch 2` trên 4 GB VRAM).
  - Nếu buộc phải dùng adapter tham chiếu của GV thay cho `adapters/n21-lora`, bắt buộc thêm `--label recorded`.
- **File đầu ra bắt buộc trong `results/`:**
  - `results/base-tool-zero.json`
  - `results/base-tool-few.json`
  - `results/base-sql-few.json`
  - `results/adapted-tool-zero.json`
  - `results/adapted-sql-few.json`
  - `results/compare.json`
  - `results/summary.md`
- **Kiểm tra:** Tất cả run có `label == "live"` (hoặc `recorded` nếu dùng adapter GV), cùng `task_ids`, có `regression` trên `sql`.

### 4.2. CP4 · Export GGUF & Round-trip Eval (`steps/4_export.py`)
- Merge adapter → `convert_hf_to_gguf.py` → GGUF `f16` → quantize `Q8_0`, `Q4_K_M` → chạy `llama-server --jinja` trên dev slice:
  ```bash
  N21_GPU_LAYERS=99 .venv/bin/python steps/4_export.py --adapter adapters/n21-lora --limit 30
  ```
  *(Lưu ý: nếu port `8090` bận, thêm `--port 8091`; nếu gặp lỗi VRAM ở `llama-server` trên 4 GB, bỏ `N21_GPU_LAYERS=99` để chạy CPU hoặc giảm `--limit`.)*
- **File đầu ra:**
  - `results/export.json`, `results/export-n21-f16.json`, `results/export-n21-Q8_0.json`, `results/export-n21-Q4_K_M.json` (commit vào `results/`).
  - `out/n21-f16.gguf`, `out/n21-Q8_0.gguf`, `out/n21-Q4_K_M.gguf` (gitignored — upload lên Drive/HF).
- **Kiểm tra:** `results/export.json` có `len(files) >= 3` (trước export + ≥ 2 file GGUF), `"template_in_gguf": true`, `"same_task_ids": true`.

### 4.3. Thí nghiệm Bonus (tuỳ chọn, tối đa +10đ theo `RUBRIC.md`)
Khuyến nghị thực hiện theo thứ tự ưu tiên chi phí thời gian thấp → cao:
1. **`+2đ` — Export với `--no-template-kwargs`** (nhanh, chỉ chạy lại bước serve trên GGUF sẵn có hoặc chạy lại `4_export.py`):
   - **Quan trọng:** Sao lưu `results/export.json` chính trước khi chạy `--no-template-kwargs` (hoặc khôi phục lại file chính sau khi ghi nhận số liệu của run `--no-template-kwargs` vào một bảng phụ trong `REPORT.md`), để `results/export.json` mặc định luôn khớp với cấu hình chuẩn.
2. **`+3đ` — So sánh `--target q_proj,v_proj`** ở số tham số tương đương (điều chỉnh `--r` để tổng `trainable_params` xấp xỉ `all-linear` `r=16`, chạy ra `--out adapters/n21-lora-attn` và so sánh với `adapters/n21-lora`).
3. **`+5đ` — Micro-sweep `r` × `lr`** (`--r 4/16/64`, `--lr 5e-5/2e-4/5e-4`), mỗi lần đổi 1 biến, lập bảng kết quả trong `REPORT.md`.
4. **`+5đ` — Train cả 2 contract (`--contracts tool sql`)** và phân tích khi đó đo regression bằng gì.

### 4.4. Hoàn thiện nộp bài & Kiểm tra cuối
1. Upload `adapters/n21-lora/` và tối thiểu file GGUF `Q8_0` / `Q4_K_M` lên Google Drive hoặc Hugging Face (để quyền xem công khai cho GV/TA).
2. Điền đầy đủ `submission/REPORT.md`:
   - `Link adapter / GGUF` (link Drive/HF mở được).
   - Bổ sung thông tin máy Agent 2 nếu khác.
   - Điền bảng `## 3` khớp chính xác 2 chữ số thập phân `pass^k` của `results/compare.json`, cùng `tokens / solved`, regression `base → adapted`, và kết luận trung thực.
   - Điền bảng `## 4` khớp `results/export.json` và nhận xét về chênh lệch điểm + chat template trong GGUF.
   - Điền `## 5 · Điều chúng tôi chưa chắc` (giới hạn số task, `k=3`, 1 seed, `--limit` nếu có).
   - Xoá hết mọi `[điền …]` / `[số]` còn sót.
3. Điền phần Thành viên 2 trong `TEAM.md` (dòng 2 bảng: `Phạm Trường Chinh`, `2A202603426` + mục `## PhamTruongChinh-2A202603426`, đóng góp `50%`).
4. Chạy kiểm tra cuối cùng:
   ```bash
   .venv/bin/python verify.py
   ```
   Phải ra `0 FAIL`.
5. Kiểm tra `git status` để chắc chắn toàn bộ `results/*.json`, `results/summary.md`, `submission/*.md`, `TEAM.md` đã được `git add` & `commit` sạch sẽ, không chứa token hay file nặng.
6. Cả 2 thành viên tự nộp link repo lên LMS và cập nhật cột `Đã nộp link LMS` → `có` trong `TEAM.md` trước **23h59 ngày lab (GMT+7)**.
