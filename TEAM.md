# LAB 21 · Nhóm

Tên nhóm: NhomTenLaNhom · Lớp: L3A · Repo: K5-L3A-Track3-Day21-NhomTenLaNhom-LoRASFT

| STT | Họ và tên | MSSV | Vai trò | Đã nộp link LMS |
|---|---|---|---|---|
| 1 | Phạm Trung Kiên | 2A202603479 | Agent 1: Setup & Tests, CP1 (Mask audit), CP2 (Data & LoRA Train), REPORT header + §1–§2 | có |
| 2 | Phạm Trường Chinh (trưởng nhóm) | 2A202603426 | Agent 2: Plan & Spec, CP3 (Compare & Regression), CP4 (Export GGUF), REPORT §3–§5, Verify | có |

# Cá nhân

Mỗi thành viên có một mục, đặt tên theo mẫu `## HoVaTen-MSSV` (không dấu).

## PhamTrungKien-2A202603479

- Checkpoint đã làm: CP1, CP2
- Đã làm gì: Cài môi trường Python (torch CUDA trên RTX 4050 Laptop 6 GB, xử lý DLL bị Windows Application Control chặn) và chạy 43/43 unit test; chạy mask audit ở cả hai mode `everything` và `decision`, viết nhận xét trong `submission/mask_audit.md`. Chạy smoke run rồi train full LoRA SFT contract `tool` ra `adapters/n21-lora`, lưu `results/train_meta.json` và điền REPORT header, §1, §2.
- Đóng góp: 50%

## PhamTruongChinh-2A202603426

- Checkpoint đã làm: CP3, CP4
- Đã làm gì: Lập `PLAN.md` và `SPEC.md` phân công 2 agent; thiết lập môi trường `.venv` (PyTorch CUDA `cu128`) và chạy 43/43 unit test; chạy CP3 so sánh base (`zero`, `few`) vs adapted (`zero`) trên 60 task dev và regression `sql` (`results/compare.json`, `results/summary.md`); chạy CP4 export GGUF (`n21-f16.gguf`, `n21-Q4_K_M.gguf`) trên 20 task dev (`results/export.json`), hoàn thiện `submission/REPORT.md` §3–§5 và kiểm tra bằng `verify.py`.
- Đóng góp: 50%
