# Task 08.03 — Hồ sơ đề xuất pilot VLM Assistant

**Ngày:** 30/11/2026 (UTC+7) · **Owner:** Nguyễn Anh Kiệt · **Source base:** `f520593d13bd7d85d6fa45aba70597fa255c3d67` · **Branch:** `feature/vlm-assistant`.

**Cập nhật thực thi** — Pilot-16 đã hoàn thành 16 ảnh và 48 câu hỏi. Thử hai pipeline trên tám ảnh chung rồi bổ sung tám ảnh khác cho Single-pass theo tiêu chí lựa chọn kỹ thuật. Tài liệu này lưu hồ sơ preflight và kế hoạch chuẩn bị 40 ảnh ban đầu. [Kết quả Pilot-16](Task08_03_Pilot16_Reduced_Scope.md) · [Chuẩn bị E14-A/B](Task08_03_E14_Preparation.md)

## 1. Mục tiêu và ranh giới

- Xác minh khả năng vận hành Generative VLM tại máy local, processor/tokenizer native, structured output tiếng Việt, ngân sách tài nguyên và pipeline đề xuất cho E14-A/B.
- Sử dụng pretrained inference; không fine-tune. Không thay đổi CNN E4, E6, E7, Energy OOD, Grad-CAM, class mapping, split và API `/predict`. Không truy cập Official Test, protected artifacts hoặc scorer-only annotations.
- Các phép đo preflight trong tài liệu này chỉ dùng ảnh màu do mã tạo trong bộ nhớ. Việc chuẩn bị bộ ứng viên Pilot-40 được ghi riêng; không chạy inference trên bộ đó trước khi hoàn thành audit và gate tương ứng, không truy cập VLM-Eval. Các phép đo dưới đây không phải số liệu nghiên cứu.

## 2. Model và security gate

| Thành phần | Revision / cấu hình đề xuất |
| --- | --- |
| Primary candidate | `Qwen/Qwen3-VL-2B-Instruct` |
| Model, processor, tokenizer revision | `89644892e4d85e24eaac8bacfd4f463576704203` |
| Model weights | `model.safetensors`, 4.255.140.312 bytes, SHA-256 `7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0` |
| Native classes | `Qwen3VLForConditionalGeneration`, `Qwen3VLProcessor`, `Qwen2TokenizerFast` |
| License theo model card | Apache-2.0 |
| Proposed compute | CUDA:0, BF16, SDPA, không quantization, batch 1 |

Đã tải 11 tệp từ đúng revision; các tệp nhỏ khớp kích thước và Git blob ID do Hub cung cấp, trọng số khớp SHA-256 LFS công bố. Trước preflight, kiểm lại SHA-256 đủ 11 tệp. Danh sách chỉ chứa weights Safetensors, cấu hình, tokenizer, template và model card; không có tệp mã model tùy chỉnh. Không phát hiện `auto_map` tại các cấu hình đã kiểm. Dùng `AutoModelForImageTextToText` và `AutoProcessor` của Transformers, `trust_remote_code=False`, `use_safetensors=True`, `local_files_only=True`; tắt kết nối Hub ở quá trình inference. Không chạy mã remote và không gửi ảnh hoặc câu hỏi ra dịch vụ inference.

Nguồn: [Model card tại revision đã pin](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203), [Transformers 4.57.3 – Qwen3-VL](https://huggingface.co/docs/transformers/v4.57.3/en/model_doc/qwen3_vl), [Qwen3-VL official source](https://github.com/QwenLM/Qwen3-VL), [PyTorch wheels 2.9.1](https://pytorch.org/get-started/previous-versions/).

## 3. Môi trường và tái lập preflight

| Hạng mục | Giá trị đã xác minh |
| --- | --- |
| OS | Windows 11 Home (10.0.26200) |
| CPU / RAM | Intel Core i9-14900HX; khoảng 31,73 GiB RAM hệ thống |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8.187,5 MiB VRAM báo bởi PyTorch |
| Driver | 621.24 (NVIDIA-SMI) |
| Python | 3.13.13 |
| PyTorch / torchvision | 2.9.1+cu128 / 0.24.1+cu128 |
| CUDA runtime | 12.8; CUDA và phép nhân tensor BF16 đã kiểm PASS |
| Transformers / Accelerate | 4.57.3 / 1.12.0 |
| Hugging Face Hub / Safetensors / tokenizers | 0.36.2 / 0.8.0 / 0.22.2 |
| Pillow / psutil / pytest | 13.0.0 / 7.2.2 / 9.2.0 |

Môi trường riêng: `D:\codex-envs\dogbreedid-task08-vlm`. Cache model ngoài repository: `D:\codex-envs\dogbreedid-task08-cache\models\Qwen3-VL-2B-Instruct-89644892`. Dependencies đã qua `uv pip check`. Không cài hoặc sửa môi trường Task 07. File pin môi trường và script preflight giữ tại cache local, không chứa dữ liệu thật.

Lệnh preflight local (không truy cập dataset):

```powershell
$env:HF_HOME = 'D:\codex-envs\dogbreedid-task08-cache\hf'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
& 'D:\codex-envs\dogbreedid-task08-vlm\Scripts\python.exe' -I -B -u -X utf8 `
  'D:\codex-envs\dogbreedid-task08-cache\preflight_qwen3_vl.py' `
  --model-dir 'D:\codex-envs\dogbreedid-task08-cache\models\Qwen3-VL-2B-Instruct-89644892'
```

SHA-256 script: `547d232045a1c844af8eb2631123fbf5d021c4931057f4a52d22d679bcdd1f15`. Script xác thực artifact trước khi load và dừng khi VRAM khả dụng thấp hơn mức kiểm tra 5.500 MiB. Đây là mức tạm cho preflight, chưa phải admission limit đã khóa.

## 4. Bằng chứng kỹ thuật thu được (synthetic)

| Check | Kết quả |
| --- | --- |
| Foundation tests trong môi trường CUDA mới | 443 passed; 0 failed |
| Load model native, hoàn toàn CUDA | PASS |
| BF16 / SDPA / không lượng tử hóa | PASS |
| Processor giới hạn 65.536–262.144 pixel | PASS; ảnh tổng hợp 1.024 × 512 được xử lý thành 247.808 pixel, `image_grid_thw = [1,22,44]` |
| Tokenizer tiếng Việt | Native Qwen2TokenizerFast hoạt động; 10 token cho một câu minh họa |
| Synthetic image + câu hỏi tiếng Việt | Sinh kết quả hai lần, cùng token IDs khi tắt sampling thực tế |

Đo sau khi model đã có sẵn trong local cache, ảnh RGB tổng hợp 256 × 256 màu đỏ, một câu hỏi tiếng Việt đơn giản; 107 input tokens, tối đa 64 output tokens, sinh 16 token mỗi lượt. Đồng bộ GPU ở biên phép đo; VRAM là số theo allocator PyTorch, không phải toàn bộ VRAM hệ thống.

| Phép đo | Giá trị |
| --- | ---: |
| Processor load | 0,422 s |
| Model load | 1,657 s |
| VRAM allocated đỉnh khi load | 4.058,96 MiB |
| Cold generation / end-to-end | 3.414,95 / 3.431,98 ms |
| Warm generation / end-to-end | 3.103,43 / 3.106,06 ms |
| Peak allocated / reserved khi inference | 4.090,55 / 4.104,00 MiB |
| Process peak working set | 4.848,23 MiB |

Raw output của cả hai lượt cuối giống nhau:

~~~~text
```json
{
  "answer_vi": "đỏ"
}
```
~~~~

`json.loads` trực tiếp trên raw text: **không hợp lệ** do dấu code fence. Đây là finding về parser/schema, không phải output đã qua Contract 04, không tính là VQA success của E14. Một phép thử đơn giản không đủ để kết luận chất lượng tiếng Việt hoặc tốc độ trên output dài hơn.

Hai lỗi cấu hình kỹ thuật đã được phát hiện và kiểm lại:

1. `AutoProcessor.from_pretrained(..., min_pixels=..., max_pixels=...)` trên môi trường này không thay đổi giá trị `image_processor.size` như dự kiến. Dùng tham số `size={"shortest_edge": 65536, "longest_edge": 262144}` và kiểm kích thước sau xử lý.
2. Transformers 4.57.3 có thể kế thừa `do_sample=True` từ generation config của model khi chỉ sửa đối tượng GenerationConfig. Lượt đầu có cảnh báo và output không giống nhau. Lượt kiểm lại tắt `use_model_defaults` và truyền `do_sample=False` trực tiếp tại `generate()`, xác minh effective config và hai chuỗi token giống nhau. Các số liệu bảng trên chỉ lấy lượt kiểm lại; chưa dùng để khóa pipeline hoặc suy ra deterministic behavior cho mọi input.

## 5. Phạm vi Pilot-40 (lập manifest và audit trước thực thi)

Pilot-40 gồm **40 ảnh, 120 cặp ảnh–câu hỏi**:

| Nhóm | Ảnh | Cặp ảnh–câu hỏi |
| --- | ---: | ---: |
| Chó trong phạm vi, 1 ảnh mỗi canonical class từ Train-2400 | 30 | 90 |
| Chó ngoài 30 giống từ nguồn phát triển được phép | 5 | 15 |
| Ảnh không phải chó từ nguồn phát triển được phép | 5 | 15 |
| **Tổng** | **40** | **120** |

Mỗi ảnh có 3 câu hỏi phù hợp nhóm, gồm quan sát trực tiếp, bất định/không nhìn thấy, kiến thức/so sánh hoặc xử lý ngoài phạm vi. Manifest ứng viên và kiểm tra cục bộ đã được lập; 40 ảnh giữ `audit_status=pending`. Đã kiểm đường dẫn với Validation/Calibration và hash lịch sử OOD-200; Thuận cần hoàn tất audit chéo VLM-Eval và development inputs theo scope được duyệt. Nếu không đủ dữ liệu hợp lệ, không tự thay bằng cohort formal.

Trước khi dùng input thật:

- Lập danh sách Image ID/Question ID, nguồn và quyền sử dụng, license/usage grant, SHA-256 và pHash. Thuận đối chiếu chính xác/gần trùng theo phạm vi phát triển được phép; review cờ Hamming ≤ 6; xác nhận tách khỏi Validation-300 và VLM-Eval formal. Không đối chiếu với Official Test.
- KB `breed-kb-v1`; manifest SHA-256 `7adcb27532c50dfe6e1896517071133a02b1a9593acbd1e168c4d0c066c5449b` được kiểm với pin độc lập do trưởng nhóm công bố tại PR #35. Kết quả kiểm native F2, caller trust và context budget ghi tại [KB Integration Checks](Task08_03_KB_Integration_Checks.md). Việc duyệt nguồn KB không cấp quyền chạy E14 formal.
- Dùng `cnn_context=null` cho cả A/B. Không truyền nhãn giống thật hoặc expected answers vào runtime. Giữ đầu vào chung sau tokenization và chỉ thay KB slot; raw/validated output, sources, lỗi và stage evidence lưu riêng theo Contract 06.

### Cấu hình ứng viên để thử, chưa khóa

- Qwen native BF16 trên CUDA, SDPA, một model resident, batch/concurrency = 1. Nếu không khả thi báo blocker; chỉ cân nhắc SmolVLM theo approval và pilot riêng.
- Native image processor với max 262.144 pixel, min 65.536 pixel. Đề xuất trần input 2.048 token (gồm image tokens và template), slot KB tối đa 512 token, output tối đa 512 token; kiểm thực tế trên schema, không silent truncate phần chung. Tất cả giá trị là giả thuyết cần đo lại.
- So single-pass (attributes + VQA trong một lượt) với multi-pass (trích thuộc tính trước KB, dùng chung snapshot bất biến A/B, rồi VQA). Kiểm bốn visibility, type/nullability, controlled values, khả năng trả lời tiếng Việt, schema/source allowlist, miss/ambiguous, độ dài câu trả lời, lỗi và giới hạn tài nguyên.
- Ghi model load, cold/warm, generation/retrieval/end-to-end, input/output token counts, peak RAM/VRAM và failures; đề xuất một warm-up và ba lượt đo lặp trên fixture đã khóa cho từng cấu hình để ước lượng nhanh. Không diễn giải p95 pilot với N nhỏ như benchmark formal. Đo CNN/Grad-CAM cùng VLM chỉ sau khi có scope regression phù hợp, phối hợp trưởng nhóm; giữ kết quả CNN riêng.
- Điều kiện dừng: không có approval/audit, sai pin hoặc quyền, đường nạp custom code chưa duyệt, không đủ VRAM, OOM, timeout đề xuất 120 s/lượt hoặc vượt budget chung. Giữ lỗi trong evidence; không tự chuyển model/device, không retry không giới hạn, không hạ ngưỡng hay thay đổi điều kiện formal để chọn kết quả đẹp. Ngưỡng triển khai và benchmark formal cần lock sau pilot.

## 6. Gate hiện tại và yêu cầu xác nhận

| Hạng mục | Trạng thái |
| --- | --- |
| H0, source và test kỹ thuật tại máy | Đồng bộ `f520593`; 443/443 pass; xác nhận consumer chính thức còn chờ |
| AC-0803-01 / AC-0803-02 | Preflight khả thi kỹ thuật; có manifest ứng viên Pilot-40, local checks pass; cross-audit/review pending và chưa chọn single/multi |
| AC-0803-05 (H2, native F2) | Kiểm kỹ thuật caller trust, context budget và actual KB binding trên synthetic đã thực hiện; còn review chính thức |
| H3 / AC-0803-06 | Cần audit và approval VLM-Eval, rubric/expected answers, phân quyền và Protocol Lock trước formal |
| H5 và E15 | Chưa thực hiện / chưa nghiệm thu |

Tiếp theo chuyển danh sách/hash Pilot-40 cho Thuận để audit, review companion loader và scope, rồi chạy pilot trên input đáp ứng điều kiện. Không chạy E14-A/B formal trước H3 và Protocol Lock.

Tài liệu chuẩn: [Quickstart](../../../../team_tasks/task08_quickstart.md), [Research Protocol](../../research_protocol.md), [Interface Contract](../../interface_contract.md), [Acceptance Criteria](../../acceptance_criteria.md), [PR #35](https://github.com/DGiang1126/dogbreedid-cv-project/pull/35).
