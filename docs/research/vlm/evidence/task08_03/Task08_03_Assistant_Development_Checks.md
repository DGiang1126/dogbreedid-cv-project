# Task 08.03 — Assistant development checks

**30/11/2026 (UTC+7)** · Nguyễn Anh Kiệt · base `f520593d13bd7d85d6fa45aba70597fa255c3d67` · `feature/vlm-assistant`.

**Trạng thái:** implementation và kiểm thử kỹ thuật local trên fixture đã hoàn thành. Không phải pilot trên development dataset, không phải kết quả E14, chưa có Protocol Lock. Chưa triển khai KB V1 thật ở caller, chưa chọn single-pass hay multi-pass cho formal.

## 1. Phạm vi code

| File | Trách nhiệm |
| --- | --- |
| `src/vlm/assistant.py` | `AssistantAdapter` thực hiện Contract 04; `extract_attributes`, `answer_question`, `execute`; prompt theo operation, trusted profile/policy, pre-call budget, JSON và schema validation, failure status, offline capture |
| `src/vlm/qwen_backend.py` | Native Qwen local, lazy load, kiểm pin/versions, CUDA BF16/SDPA; native tokenizer, image processor, token-level KB slot, generation, timeout/OOM boundary |
| `tests/vlm_foundation/test_assistant.py` | 71 test synthetic: DTO bindings, vocabulary, visibility/nullability, source allowlist, lỗi parse/schema, budget/failures, raw evidence nối Contract 06, import isolation |
| `scripts/verify_vlm_assistant.py` | Kiểm thử native trên RGB màu tổng hợp trong bộ nhớ, so token parity với KB fixture; có các operation độc lập và luồng multi-pass dùng snapshot đã validate |
| `requirements-vlm-assistant.txt` | Dependencies tùy chọn của proposal, tách khỏi CNN baseline |

Adapter không tự cấp approval, infer policy từ DTO, chọn class CNN, chấm output hoặc gọi retrieval thật. Caller truyền `AssistantScope` độc lập gồm policy, mapping, retrieval đã validate khi áp dụng và offline flag. Dữ liệu đi vào prompt chỉ gồm RGB, operation, câu hỏi, CNN context được phép, intermediate attributes đã xác thực và KB text nguyên văn. Run IDs, class labels và expected answers không được chuyển vào prompt. Với runtime observation_only, E15 phải render controlled attributes và không công bố free text gợi ý giống như Contract 05 đã quy định.

`AssistantResult` giữ metadata do server lấy từ request/profile. `execute_with_capture()` chỉ có ở offline scope, giữ raw output, parse/schema status, dispatch flag, evidence digest, token counts và latency riêng. Output Markdown fence, JSON duplicate key, thiếu trường, giá trị ngoài vocabulary hoặc nguồn ngoài allowlist bị từ chối; **không** strip fence / sửa JSON / tạo fallback giả để tính model success. Việc parse raw trực tiếp nhất quán với `validate_e14_evidence()`. Timeout/OOM khi nạp không tạo invocation giả; lỗi sau khi model thực sự được gọi giữ dispatch evidence. Timeout native `max_time` là cooperative, kết quả muộn bị từ chối sau khi lời gọi kết thúc; controller E15 quản lý deadline/worker.

## 2. Kết quả unit/contract test

| Môi trường | Suite | Kết quả |
| --- | --- | ---: |
| Task 08 CUDA | `tests/vlm_foundation` | **514 passed** |
| Task 06 CPU (không cần thư viện VLM) | `tests/vlm_foundation` | **514 passed** |

Gồm 443 test Foundation ban đầu và 71 test mới. Test import isolation xác nhận module assistant/backend import được không cần torch/transformers/PIL. Fault fixtures mô phỏng OOM/timeout, không cố ý làm quá tải GPU thật. Không chạy Official Test hoặc suite ngoài phạm vi VLM trong lượt này.

## 3. Native synthetic smoke và tiến trình review prompt

- Model: `Qwen/Qwen3-VL-2B-Instruct`, revision `89644892e4d85e24eaac8bacfd4f463576704203`. Môi trường và pin như [Pilot Proposal](Task08_03_Pilot_Proposal.md).
- Profile proposal cuối: `bed510bd0d8b052572c510261339a28de66b90cb851beabbf960bc6a7b4c9264`; prompt `task08.03-assistant-v3-proposal`, BF16/SDPA, greedy native, input ≤ 2.048 token, KB ≤ 512 token, output ≤ 512 token, batch 1. Digest không phải approval.
- Input: ảnh RGB 256 × 256 đồng màu đỏ, tạo trong memory; không chứa chó; question "Ảnh có màu chủ đạo nào? Có thể nhìn thấy chó không?". EvalRef synthetic chỉ dùng để kiểm DTO capture, không đại diện cho lượt E14.

Review trước khi chọn template đề xuất:

| Prompt | Kết quả schema trên 3 operation | Finding |
| --- | --- | --- |
| v1 | 1/3 | VQA lặp input JSON; extraction sai kiểu coat_color, disposition và thiếu trường, sinh đặc điểm chó dù ảnh không có chó. Adapter từ chối hai output invalid. Combined qua schema nhưng không có thuộc tính. |
| v2 | 3/3 | Cả ba qua JSON/schema; extraction đánh dấu hai tai not_visible thay vì not_applicable; VQA và combined bỏ sót màu ảnh. |
| v3 | 3/3 | Tách task rõ, nhắc visibility và trả lời nhiều ý. Extraction đủ 8 not_applicable; VQA trả lời cả hai ý; combined vẫn bỏ sót màu. |

Chỉ điều chỉnh trên fixture tổng hợp, không quan sát cohort pilot/formal. Tất cả số liệu dưới đây là đo kỹ thuật trên mẫu tổng hợp đơn lẻ, không quy đổi thành VQA Accuracy, latency benchmark formal hoặc bằng chứng E14-B tốt hơn E14-A.

### Lượt cuối v3, operation độc lập

| Operation | Parse / schema | Input / output tokens | Generation (ms) | E2E (ms) | Peak VRAM allocated (MiB) | Nhận xét nội dung |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| VQA | ok / valid | 783 / 48 | 4.589,23 | 9.327,76 | 4.287,90 | Trả lời không thấy chó và màu đỏ; answered |
| Attributes | ok / valid | 969 / 164 | 8.252,47 | 8.258,84 | 4.364,77 | Đủ 8 thuộc tính, tất cả not_applicable/null |
| Attributes and VQA | ok / valid | 1.139 / 172 | 8.372,67 | 8.378,90 | 4.445,38 | Đủ 8 thuộc tính not_applicable; answer chỉ nói không thấy chó, abstained; thiếu màu |

Raw VQA (không sửa):

```json
{"attributes":[],"answer_vi":"Không thể nhìn thấy chó trong ảnh.Ảnh có màu chủ đạo là đỏ.","disposition":"answered","uncertainty":"unspecified","abstention_reason":null,"source_ids":[]}
```

### Luồng multi-pass trên cùng fixture

Extraction đã validate và serialize compact UTF-8, sau đó VQA nhận nguyên tuple bất biến. Hash snapshot: `a5dd491be1165200006c3c851d2d56a2790833a63cdcaf6b3b43d5d8f635e75f`. Không tái sinh attributes ở stage VQA.

| Stage | Parse / schema | Input / output tokens | Generation (ms) | E2E (ms) | Peak VRAM (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Attributes | ok / valid | 969 / 164 | 8.752,11 | 13.513,97 | 4.371,81 |
| VQA dùng snapshot | ok / valid | 912 / 52 | 4.525,42 | 4.531,38 | 4.338,34 |

VQA dùng snapshot trả lời cả hai ý nhưng khai disposition=abstained với lý do không có chó, dù câu hỏi màu vẫn có thể trả lời. Đây là ví dụ phân biệt schema hợp lệ và chất lượng ngữ nghĩa cần rubric. Chưa quyết định chọn multi-pass từ mẫu này.

### Native common-input parity

KB fixture (không phải KB V1) được renderer giả lập tạo đúng context, validator liên kết bằng native tokenizer. A và B dùng cùng RGB, câu hỏi, profile, operation và policy. A: 780 input tokens / 0 retrieval tokens. B: 793 input tokens / 43 KB tokens (đếm cả role/delimiter/header khi có context; overhead template rỗng cũng nằm trong input total). SHA-256 của **actual token IDs bên ngoài slot KB + processed RGB tensor/grid**:

`89a36888f3a73338a3d013d00da4c1397e203041e39a55d7912dc3c213e9ecf4`

Giống nhau giữa A và B. Đổi câu hỏi làm digest khác; input chứa reserved chat control token bị từ chối trước model call. Không silent truncate phần chung. B mới kiểm prepare, chưa phải E14-B inference với KB V1.

## 4. Tái lập

Từ root repository, dùng môi trường ở proposal:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTEST_ADDOPTS = ''
$env:PYTEST_PLUGINS = ''
& 'D:\codex-envs\dogbreedid-task08-vlm\Scripts\python.exe' -B -m pytest --noconftest -o addopts= -p no:cacheprovider -q tests/vlm_foundation

$env:HF_HOME = 'D:\codex-envs\dogbreedid-task08-cache\hf'
$model = 'D:\codex-envs\dogbreedid-task08-cache\models\Qwen3-VL-2B-Instruct-89644892'
& 'D:\codex-envs\dogbreedid-task08-vlm\Scripts\python.exe' -I -B -u -X utf8 scripts/verify_vlm_assistant.py --model-dir $model --operation vqa --operation attributes --operation attributes_and_vqa --require-success
& 'D:\codex-envs\dogbreedid-task08-vlm\Scripts\python.exe' -I -B -u -X utf8 scripts/verify_vlm_assistant.py --model-dir $model --multi-pass --require-success
```

Local files SHA-256 (checkout bytes tại lượt kiểm):

| File | SHA-256 |
| --- | --- |
| assistant.py | `2eae87c32def911aacfa81f1fadf22a204741a8e80c9b814f2ec83f89cf7f9d6` |
| qwen_backend.py | `959fdf9bf2a0ae3aee6af8ff34e50e28885ffc1bba8df90b1beb42d1530c32cf` |
| verify_vlm_assistant.py | `49e8a2e45224e3edd6c19bb05a63c1ff3ab2c3799e5933dbcd107ccd03598d68` |
| test_assistant.py | `77bfd83a1ce50256416a9341b40777515e322182c418e0a89c35f5559f8b8ffc` |
| requirements-vlm-assistant.txt | `fad1dfb59c7f8d4b142e2517faf2ec8277241875b144c4c02e9d1853e106289f` |

## 5. Giới hạn và bước tiếp theo

- Bằng chứng kỹ thuật synthetic hỗ trợ AC-0803-03 và AC-0803-04; semantic quality, deployment threshold, profile/pipeline và toàn bộ nghiệm thu vẫn chờ pilot/lock/verifier.
- AC-0803-02: đã có primitives single/multi-pass và snapshot serializer; lựa chọn pipeline và paired stage evidence formal còn chờ.
- AC-0803-05/H2: native token counter và context binding synthetic sẵn sàng. Còn phải xác nhận trusted pin, caller policy/F2, nguồn được phép và thử với KB V1 thật. Không suy diễn từ fixture là đã nghiệm thu retrieval.
- AC-0803-06–12: H3, approval input pilot, staged lock, evaluator, metrics và human scoring formal chưa thực hiện.
- Không chỉnh CNN, Grad-CAM, Gradio, contracts/evidence chung, KB/Prompt Bank hoặc dữ liệu của Thuận. Chỉ thay đổi local trong ownership Task 08.03; chưa push/merge.
