# PLAN · LAB 21 · LoRA SFT (`NhomTenLaNhom` — 2 Agents)

## 1. Thông tin chung & Mục tiêu
- **Nhóm:** `NhomTenLaNhom` · **Lớp:** `L3A`
- **Repo:** `K5-L3A-Track3-Day21-NhomTenLaNhom-LoRASFT`
- **Đường đi:** **LogiX** (mặc định)
  - Model: `Qwen/Qwen3-0.6B`
  - Train **Contract A (`tool`)**: 6 tool (`get_shipment`, `find_vehicles`, `assign_vehicle`, `update_status`, `notify_customer`, `create_ticket`) theo 5 luật vận hành, chấm bằng end-state SQLite.
  - Regression check **Contract B (`sql`)**: viết một câu `SELECT` SQLite trong khối ```` ```sql ```` (đo xem adapter có làm hỏng contract không được train hay không).
- **Câu hỏi cốt lõi:** Model `Qwen/Qwen3-0.6B` đã fine-tune LoRA SFT có thắng được chính nó khi dùng prompt tốt nhất (`zero` hoặc `few`, thêm `--many` nếu cần) trên cùng bộ task dev hay không?
- **Nguyên tắc bắt buộc (`RULES.md` & `RUBRIC.md`):**
  - Mọi con số trong `submission/mask_audit.md` và `submission/REPORT.md` phải lấy trực tiếp từ `results/` và `train_meta.json`, tuyệt đối không bịa số liệu.
  - Không commit `adapters/*`, `out/*`, `.venv*/`, hay token/API key.
  - Không `git push` tự động nếu chưa kiểm tra `python verify.py`.

---

## 2. Phân công 2 Agent (50% / 50%)

| Thành viên | Vai trò | Phạm vi công việc | Tiêu chí Rubric phụ trách | Thời gian dự kiến |
|---|---|---|---|---|
| **Agent 1 (Thành viên 1):** Phạm Trung Kiên (`2A202603479`) | Setup, Data/Mask, Train (Phần 1) | Cài môi trường `.venv` + chạy 43 unit test; **CP1** (`1_mask_audit.py` + nhận xét `submission/mask_audit.md`); **CP2** (`2_train.py --smoke` & full train `adapters/n21-lora`); lưu `results/train_meta.json`; điền `submission/REPORT.md` (§1, §2, header) & `TEAM.md` (Phần 1). | CP1 Mask audit (**15đ**) + CP2 Dữ liệu & held-out (**20đ**) | ~55–65 phút |
| **Agent 2 (Trưởng nhóm, chủ repo):** Phạm Trường Chinh (`2A202603426`) | Eval, Export, Báo cáo cuối & Bonus (Phần 2) | Lập `PLAN.md`, `SPEC.md`; nhận bàn giao `adapters/n21-lora`; **CP3** (`3_compare.py` so sánh base best prompt vs adapted & regression SQL); **CP4** (`4_export.py` merge → GGUF f16/Q8_0/Q4_K_M → serve & đo lại dev slice); upload adapter + GGUF lên Drive/HF; thí nghiệm Bonus (tùy chọn); hoàn thiện `submission/REPORT.md` (§3, §4, §5, link); cập nhật `TEAM.md` (Phần 2); chạy `python verify.py` đạt `0 FAIL`. | CP3 So sánh công bằng (**25đ**) + CP3 Regression (**15đ**) + CP4 Round-trip export (**10đ**) + Trung thực (**15đ**) + Bonus (tối đa **+10đ**) | ~45–60 phút |

---

## 3. Ma trận sở hữu file (Tránh xung đột merge)

| File / Thư mục | Agent 1 (Phần 1) | Agent 2 (Phần 2) | Ghi chú |
|---|---|---|---|
| `PLAN.md`, `SPEC.md` | Đọc & làm theo (cập nhật phần cứng của mình) | **Tạo & sở hữu** | Tham chiếu chuẩn bàn giao |
| `TEAM.md` | Điền header, dòng 1 bảng & `## PhamTrungKien-2A202603479` | Điền dòng 2 bảng & `## PhamTruongChinh-2A202603426` | Mỗi người cập nhật cột `Đã nộp link LMS` sau khi nộp |
| `submission/mask_audit.md`, `results/mask_audit.json` | **Tạo, viết nhận xét, xoá `<!-- auto -->`** | Không sửa | CP1 deliverable |
| `adapters/n21-lora/` (gitignored) | **Train & tạo artifact** | Đọc để chạy CP3/CP4 & upload HF/Drive | Không commit vào git |
| `results/train_meta.json` | **Copy từ `adapters/n21-lora/train_meta.json`** | Đọc để đối chiếu nếu cần | Commit vào git để lưu bằng chứng CP2 |
| `results/base-*.json`, `results/adapted-*.json`, `results/compare.json`, `results/summary.md` | Không tạo | **Chạy `3_compare.py` & commit** | CP3 deliverables |
| `results/export*.json`, `out/*.gguf` (gitignored) | Không tạo | **Chạy `4_export.py`, commit `results/export*.json`, upload GGUF** | CP4 deliverables |
| `submission/REPORT.md` | Điền header (trừ link adapter/GGUF) + `§1` + `§2`; giữ nguyên placeholder `§3–§5` | Điền link adapter/GGUF + `§3` + `§4` + `§5` + mục Bonus (nếu làm) | Tuyệt đối khớp số từ `results/*.json` |

---

## 4. Ràng buộc phần cứng & Chiến lược bàn giao

### Phần cứng tại máy Agent 1
- **GPU:** `NVIDIA GeForce RTX 4050 Laptop` (**6 GB VRAM**, kiến trúc Ada compute `8.9` → `labkit/device.py` tự chọn `cuda` + `bf16`).
- **Lưu ý VRAM khi train (`steps/2_train.py`):**
  - Mặc định của script trên CUDA là `batch_size=2`. Với vocabulary 151,936 của Qwen3, logits cross-entropy ở batch 2 dễ gây CUDA OOM trên laptop 6 GB VRAM (≈1.2 GB đã bị màn hình chiếm).
  - **Thực tế (RTX 4050 6 GB):** smoke run với batch mặc định `2` (accum 4) chạy không OOM, nên full run giữ nguyên batch 2 — đúng config chuẩn của lab. Nếu máy khác bị OOM thì mới dùng phương án dưới.
  - **Phương án dự phòng:** chạy với `--batch 1`. Vì `effective_batch=8` cố định trong `labkit/train.py`, Trainer tự đặt `gradient_accumulation_steps=8` (tương đương toán học với `batch=2, accum=4`, không đổi hyperparameters `r=16, α=32, lr=2e-4, epochs=1.0`).
- **Lưu ý VRAM khi eval (`steps/3_compare.py`):**
  - `HFBackend` chạy ở `bf16` trên Ampere (`compute >= 8.0`). Trên GPU 4–6 GB nên dùng `--batch 4` (thay vì mặc định `16`) để tránh OOM khi độ dài context prompt `few-shot` tăng. Trên Colab T4 (16 GB VRAM, `fp32` theo `labkit/generate.py`) có thể giữ `--batch 8` hoặc `16`.
  - Nếu máy Agent 2 quá chậm hoặc không có GPU: có thể chuyển sang Colab T4 (`notebooks/Lab21_colab.ipynb`), hoặc dùng `--limit 20` nhất quán cho mọi run (ghi rõ trong `REPORT.md §5`), hoặc dùng adapter tham chiếu của GV với cờ bắt buộc `--label recorded`.

### Bàn giao từ Agent 1 → Agent 2
1. Các file văn bản & JSON đã sẵn sàng trong git: `PLAN.md`, `SPEC.md`, `TEAM.md`, `submission/mask_audit.md`, `submission/REPORT.md` (đã điền §1–§2), `results/mask_audit.json`, `results/train_meta.json`.
2. Artifact nhị phân không nằm trong git (`.gitignore` bỏ qua `adapters/*`): thư mục `adapters/n21-lora/` (gồm `adapter_config.json`, `adapter_model.safetensors`, `train_meta.json`, tokenizer files).
   - Nếu Agent 2 chạy trên cùng workspace: dùng trực tiếp `adapters/n21-lora`.
   - Nếu Agent 2 chạy trên máy khác / Colab: Agent 1 nén `adapters/n21-lora/` gửi trực tiếp hoặc upload lên Drive/HF để Agent 2 tải về đúng đường dẫn `adapters/n21-lora/`.

---

## 5. Checklist hoàn thành tổng thể (theo `SUBMISSION.md`)
- [ ] **Phần 1 (Agent 1):** `PLAN.md` & `SPEC.md` hoàn chỉnh
- [ ] **Phần 1 (Agent 1):** `.venv` hoạt động, `pytest -q tests` qua 43/43 test
- [ ] **Phần 1 (Agent 1):** `submission/mask_audit.md` có nhận xét 3–5 câu, đã xoá `<!-- auto -->`, `results/mask_audit.json` ở mode `decision`
- [ ] **Phần 1 (Agent 1):** `adapters/n21-lora` train xong (có smoke test trước), `results/train_meta.json` được lưu
- [ ] **Phần 1 (Agent 1):** `submission/REPORT.md` xong header + §1 + §2; `TEAM.md` xong thông tin nhóm + Phần 1
- [ ] **Phần 2 (Agent 2):** `steps/3_compare.py` hoàn thành, đủ `base-*`, `adapted-*`, `compare.json`, `summary.md`
- [ ] **Phần 2 (Agent 2):** `steps/4_export.py` hoàn thành, có `results/export.json` (≥ 2 file GGUF, `template_in_gguf: true`)
- [ ] **Phần 2 (Agent 2):** Upload `adapters/n21-lora` & GGUF lên Drive/HF, điền link vào `submission/REPORT.md`
- [ ] **Phần 2 (Agent 2):** Hoàn thiện `submission/REPORT.md` (§3, §4, §5) & `TEAM.md` (Thành viên 2)
- [ ] **Cả nhóm:** `python verify.py` đạt `0 FAIL`, commit `results/`, nộp link repo lên LMS cho từng cá nhân và cập nhật `Đã nộp link LMS` → `có` trong `TEAM.md`.
