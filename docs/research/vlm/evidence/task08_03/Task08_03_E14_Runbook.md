# Chạy và chấm E14-A/B sau bàn giao H3

Quy trình này dùng cấu hình Qwen3-VL Single-pass của Task 08.03 trên commit được chốt trong staged Protocol Lock. Người điều phối có quyền đọc dữ liệu đánh giá và hồ sơ chấm H3 để xác minh gói đầu vào. Adapter mô hình chỉ nhận RGB, câu hỏi, cấu hình và ngữ cảnh do policy cho phép. Các output chi tiết và phiếu chấm được lưu theo quyền của evaluator và reviewer. [Quy trình nghiên cứu](../../research_protocol.md#8-research-protocol-lock) · [Phân công H3/H5](../../../../team_tasks/24_11_task.md#vii-phụ-thuộc-và-mốc-bàn-giao-h0h6)

## 1. Chuẩn bị nguồn và môi trường

Dùng commit Git ghi trong lock. Cài môi trường Task 08.03 với PyTorch CUDA, GPU hỗ trợ BF16 và đúng phiên bản dependencies. Bộ chạy dùng bản Qwen3-VL-2B-Instruct tại cache local, revision `89644892e4d85e24eaac8bacfd4f463576704203`. Đường dẫn `--model-dir` là thư mục chứa snapshot đã được chấp thuận và xác minh. [Yêu cầu môi trường](../../../../../requirements-vlm-assistant.txt) · [Thiết lập Qwen](../../../../../src/vlm/qwen_backend.py)

Đặt bản kê `handoff.json` ở thư mục mà người điều phối được phép đọc. Dùng mẫu bản kê và mẫu kế hoạch chấm. Tên tệp dưới đây là đường dẫn tương đối từ bản kê. Nhóm có thể điền đường dẫn đúng của gói đang dùng. Ghi SHA-256 của từng tệp đúng theo byte của bản đã duyệt. Giữ mã SHA-256 của bản kê từ kênh bàn giao Protocol Lock để kiểm khi chạy. [Mẫu bản kê](../../../../../configs/experiments/e14_handoff.example.json) · [Mẫu kế hoạch chấm](../../../../../configs/experiments/e14_review_plan.example.json)

| Thành phần | Nội dung |
| --- | --- |
| `lock_ref`, `scope_ref`, `protocol_revision`, `git_sha`, `environment_ref` | Các tham chiếu đã duyệt và commit triển khai tương ứng. `benchmark_warmups` là số lượt warm-up tổng hợp sau lượt cold nếu lock có chọn đo startup. |
| `config_a`, `config_b` | Hai YAML đã khóa, gồm `status: locked`. Điền các trường chờ trong hai mẫu nháp, gồm `lock_ref`, `profile_approval_ref`, hash manifest, questions, annotations và policy cùng phiên bản rubric. Phần `shared` của hai tệp phải giống nhau. [Mẫu A](../../../../../configs/experiments/e14a_vlm_without_kb.yaml) · [Mẫu B](../../../../../configs/experiments/e14b_vlm_with_kb.yaml) |
| `manifest`, `questions`, `annotations`, `audit`, `rubric` | Hồ sơ H3. Ba tệp đầu theo các kiểu NDJSON `vlm_eval_image`, `question` và `annotation` của Contract 06. Audit và rubric giữ định dạng do nhóm bàn giao. [Contract 06](../../interface_contract.md#8-contract-06--evaluation-và-evidence) |
| `question_policy` | Mảng JSON với một mục cho mỗi cặp `image_id` và `question_id`. Các trường còn lại là `policy_mode`, `lookup_kind` và `named_mentions`. Kiệt hoặc evaluator điền từ câu hỏi đã duyệt và policy đã khóa. |
| `review_plan` | Phiên bản rubric, hai ID reviewer, ID người phân xử, seed xáo thứ tự và đường dẫn ảnh có quyền đọc của reviewer theo Image ID. Chọn các trường chấm và trọng số kappa theo rubric. |

Ví dụ một mục policy dùng tên giống đã nêu trong câu hỏi.

```json
{
  "image_id": "EXAMPLE-IMAGE",
  "question_id": "Q01",
  "policy_mode": "breed_context_allowed",
  "lookup_kind": "named_breeds",
  "named_mentions": ["Siberian Husky"]
}
```

Với câu hỏi quan sát, dùng `observation_only`, `not_needed` và danh sách tên rỗng theo policy đã duyệt. `policy_mode: null` đánh dấu mẫu bị chặn trước khi gọi mô hình. Mỗi nhánh giữ một bản ghi cho mẫu đó.

`--image-root` là thư mục ảnh đã cấp cho evaluator. Khi `image_ref` trỏ thẳng đến tệp tương đối trong thư mục này, dùng trực tiếp manifest. Khi `image_ref` là mã tham chiếu, thêm `--image-map` trỏ đến JSON ánh xạ mỗi mã sang tên tệp tương đối. Bộ chạy tính lại SHA-256 của từng tệp ảnh theo manifest trước khi giải mã.

## 2. Kiểm tra và chạy cả cặp

Thực hiện các lệnh từ thư mục gốc repo trong PowerShell. Sửa đường dẫn và dùng SHA-256 bản kê do nhóm xác nhận.

```powershell
$E14Common = @(
    '--handoff', 'D:\e14-h3\handoff.json',
    '--lock-sha256', '<SHA-256 ban ke da duyet>'
)
$E14Images = @('--image-root', 'D:\e14-h3\evaluation\images')
$E14RunDir = 'D:\e14-private\run-01'
python -B scripts/run_vlm_e14.py check @E14Common @E14Images
python -B scripts/run_vlm_e14.py run @E14Common @E14Images --model-dir 'D:\models\qwen3-vl-2b' --run-dir $E14RunDir
```

Lệnh `check` đọc bản kê, kiểm hash, khớp ảnh, câu hỏi và hồ sơ chấm, đồng thời kiểm ảnh tại đường dẫn được cấp. Lệnh `run` kiểm tiếp phần đầu vào sau processor/tokenizer ở A và B trước lượt sinh. Kết quả preflight lưu trong `run_pair.json`. Sau khi kiểm cặp, runner lưu hai mã Run ID, trace, lỗi, `benchmark_summary.json` và hash evidence. Nếu có kế hoạch startup đã khóa thì `startup_benchmark.json` lưu thời gian tải trọng số, lượt cold và các lượt warm-up tổng hợp. Các lượt tổng hợp nằm ngoài mẫu số E14.

`--run-dir` là một thư mục mới trong kho riêng cho evaluator. Nếu một lượt bị ngắt, giữ evidence tại đó và chọn một thư mục mới cho lần chạy được phép tiếp theo. Chỉ tạo gói chấm khi cả hai lượt có trạng thái `COMPLETED`.

## 3. Tạo gói chấm và tổng hợp phiếu

```powershell
$E14ReviewDir = 'D:\e14-review\packet-01'
python -B scripts/run_vlm_e14.py packets @E14Common --run-dir $E14RunDir --review-dir $E14ReviewDir
```

Trong thư mục gói chấm có `responses.ndjson` và hai tệp phiếu trống. Cấp mỗi reviewer phiếu của họ cùng ảnh, phản hồi và rubric theo quyền đã duyệt. Bảng nối Response ID với nhánh được giữ trong `review_private` của thư mục chạy.

Reviewer điền `labels` theo rubric và `submitted_at` UTC dạng `YYYY-MM-DDTHH:MM:SSZ`. Mỗi phản hồi cần có `vqa_correct` là `true` hoặc `false`. Theo các trường có trong kế hoạch, nhập danh sách ID thuộc tính đúng, nhãn hallucination, `claims` dạng `[số claim có căn cứ, tổng số claim chấm được]`, số citation đúng và mức tiếng Việt. Dùng `null` cho trường phụ khi rubric đánh dấu trường đó không áp dụng.

```powershell
$E14ReviewArgs = @(
    '--run-dir', $E14RunDir,
    '--review-dir', $E14ReviewDir,
    '--labels-1', 'D:\e14-private\reviewer-1.ndjson',
    '--labels-2', 'D:\e14-private\reviewer-2.ndjson'
)
python -B scripts/run_vlm_e14.py score @E14Common @E14ReviewArgs --report 'D:\e14-private\review-01.json'
```

Khi còn bất đồng, lệnh trả mã `3`, lưu mức đồng thuận ban đầu và tạo `review-01_adjudication_blank.ndjson`. Người phân xử điền `final_labels` và `resolution_note` cho từng Response ID cần kết luận. Chạy lại với `--adjudications` trỏ đến phiếu kết luận và một đường dẫn báo cáo mới. Báo cáo `SCORED` lưu độ chính xác VQA dùng mẫu số toàn cohort, chênh lệch B − A, métrics theo loại câu hỏi và kết quả chấm. Ngưỡng nghiệm thu áp dụng theo hồ sơ đã khóa của nhóm.

## 4. Xác minh bản bàn giao

```powershell
python -B -m pytest -p no:cacheprovider tests/vlm_foundation/test_e14_handoff_cli.py -q
```

Fixture tạo gói H3 giả, chạy cả bốn lệnh trên 5 ảnh, giữ câu lỗi trong mẫu số và thử trường hợp mở gói đã thay đổi hash. Các kết quả kiểm thử phục vụ nghiệm thu phần triển khai. Hồ sơ tiến độ ghi các bước đang chờ dữ liệu thật. [Tiến độ và trở ngại](Task08_03_E14_Preparation.md#bàn-giao-tiến-độ-và-các-bước-đang-vướng)
