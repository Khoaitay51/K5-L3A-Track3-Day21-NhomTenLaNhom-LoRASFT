# Mask audit · A-0002 · decision 3/4

Người dùng: Lo lx-0260 bi tre, doi sang xe khac phu hop giup toi.

## Phần được tính loss (37 / 1194 token)

```text
<tool_call>
{"name": "assign_vehicle", "arguments": {"shipment_id": "LX-0260", "vehicle_id": "XL-89"}}
</tool_call><|im_end|>
```

## Phần bị loại khỏi loss (trích)

```text
"customer_id": "C-002", "origin_hub": "CT1", "dest_city": "Cần Thơ", "status": "in_transit", "cold_chain": 0, "weight_kg": 1800, "promised_date": "2027-03-13", "vehicle_id": "XL-90"}
</tool_response><|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "find_vehicles", "arguments": {"hub": "CT1", "vehicle_type": "truck", "min_capacity_kg": 1800}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
[{"vehicle_id": "XL-89", "type": "truck", "capacity_kg": 3000}, {"vehicle_id": "XL-87", "type": "truck", "capacity_kg": 5000}]
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>


```

| Kiểm tra | Kết quả |
|---|---|
| Tool result có bị tính loss không | False |
| Prompt lúc inference là prefix của text training | True |
| Số token supervised theo mode | {'decision': 37, 'all-assistant': 106, 'everything': 1194} |
| Render cả trajectory: số lượt có prefix đúng | 1/4 |

## Nhận xét của bạn

Ở mode `decision`, loss chỉ rơi vào 37 / 1194 token (3.1%) của dòng A-0002 · decision 3/4: đúng một khối `<tool_call>{assign_vehicle …}</tool_call><|im_end|>`. Toàn bộ phần còn lại bị loại: system prompt (luật + schema 6 tool), câu của người dùng, hai lượt gọi tool trước đó và cả hai `<tool_response>`. Tool result không được tính loss vì đó là lời của thế giới (SQLite trả về), không phải quyết định của model; nếu train lên nó, model học cách tự viết observation (bịa ra xe `XL-89` còn trống) thay vì gọi tool và đọc kết quả thật. Khi chạy `--mode everything`, số token mang loss tăng từ 37 lên 1194 (100%) và audit báo `tool results supervised?: True`: gradient bị chi phối bởi việc chép lại system prompt và tool response chứ không phải bởi quyết định cần học (mode `all-assistant` là 106 token, gồm cả các lượt assistant trước). Ngoài ra, render cả trajectory thành một dòng chỉ cho prefix đúng ở 1/4 lượt, vì template Qwen3 chỉ chèn `<think>\n\n</think>\n\n` ở lượt assistant cuối; do đó nhóm tách mỗi quyết định thành một dòng để prompt lúc inference luôn là prefix của text lúc train (`prompt_alignment_ok = True`).
