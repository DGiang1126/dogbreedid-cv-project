# Task 08.03 — Chuẩn bị E14-A/B sau Pilot-16

## Bàn giao tiến độ và các bước đang vướng

Quy trình bàn giao có các lệnh `check`, `run`, `packets` và `score`. Người nhận dùng bản H3 và staged Protocol Lock đã duyệt để chạy theo hướng dẫn. [Hướng dẫn chạy E14 và chấm](Task08_03_E14_Runbook.md)

Tính đến 01/12/2026, phần triển khai bàn giao gồm assistant tiếng Việt, tích hợp KB V1, hai cấu hình nháp, bộ chạy E14 và công cụ chấm. Kiểm thử Foundation đạt 609/609 sau khi bổ sung quy trình dùng tệp bàn giao. Bản đề xuất Protocol Lock đã ghi cấu hình, phạm vi và cách chấm theo tài liệu của nhóm. [Phân công Task 08.03](../../../../team_tasks/24_11_task.md#v-task-0803--nguyễn-anh-kiệt)

### Đánh giá đã thực hiện khi chờ H3

Tái tính kết quả từ hai lượt chạy Pilot-16 đã lưu và thu được cùng số liệu với bản trước. Phép kiểm dùng 16 ảnh và 48 câu hỏi trên mỗi nhánh. Cả 48 cặp A/B khớp phần đầu vào chung sau processor/tokenizer. [Báo cáo Pilot-16](Task08_03_Pilot16_Reduced_Scope.md)

| Chỉ số trên Pilot-16 | E14-A trong pilot | E14-B trong pilot |
| --- | ---: | ---: |
| JSON đọc được | 45/48 (93,75%) | 45/48 (93,75%) |
| Đầu ra qua schema | 44/48 (91,67%) | 44/48 (91,67%) |
| Thuộc tính khớp chú thích nháp | 11/41 (26,83%) | 11/41 (26,83%) |
| Latency p50 / p95 trên 44 lượt hợp lệ | 20,84 / 28,66 giây | 20,52 / 26,86 giây |

Nhánh B ghi 10 lượt truy xuất đủ, 1 lượt truy xuất một phần, 1 lượt không tìm thấy và 36 lượt không áp dụng retrieval. B có mã tài liệu tham chiếu trên 3/11 câu mà chú thích nháp yêu cầu dẫn nguồn. Tỷ lệ 44/48 đo tính hợp lệ của cấu trúc. Độ đúng nội dung, căn cứ của nhận định và tính đúng của nguồn cần phiếu chấm độc lập theo rubric.

Bản tái tính nằm trong thư mục cục bộ `pilot16_recheck_20261201`. `pilot16_metrics.json` giữ các mẫu số và mã lượt chạy. `draft_blinded_packets.ndjson` có 96 dòng, gồm 88 phản hồi có nội dung hợp lệ và 8 dòng thiếu đầu ra hợp lệ. Evaluator dùng `private_review_image_map.json` để nối mã ảnh trong gói chấm với ảnh pilot được cấp. Bảng `pilot16_audit_hashes.csv` lấy SHA-256 và pHash từ manifest của đúng 16 ảnh đã chạy, kèm mã nhóm và hash manifest để hỗ trợ Thuận đối chiếu nếu cần. Phiếu chấm của reviewer cho Pilot-16 đang chờ thực hiện.

### Điều kiện để tiếp tục E14 chính thức

| Bước | Tình trạng và trở ngại | Điểm tiếp tục |
| --- | --- | --- |
| Tiếp nhận dữ liệu và hồ sơ chấm | Chưa có gói H3 đã bàn giao cho evaluator. Cần manifest, câu hỏi, audit, rubric và các tham chiếu đã duyệt. | Thuận bàn giao đúng phiên bản và phạm vi được cấp. Kiệt đối chiếu hash và quyền đọc. |
| Kiểm tra cohort thật và chốt lock | Hai cấu hình khớp theo kiểm tra local. Các trường H3 và mã khóa vẫn ở trạng thái nháp. | Dùng projection được cấp để kiểm cặp đầu vào, xác nhận snapshot KB và trình Đông Giang duyệt staged Protocol Lock. |
| Chạy formal E14-A/B | `BLOCKED` trong hồ sơ này do thiếu H3 đã bàn giao và lock đã duyệt. Bộ chạy đã kiểm bằng dữ liệu giả. | Chạy hai nhánh trên cùng cohort đã khóa và lưu đủ trace, kể cả thất bại. |
| Chấm chính thức và hoàn tất H5 | Chờ đầu ra E14 hợp lệ, rubric đã khóa và hai bộ nhãn độc lập. | Lập gói chấm, xử lý bất đồng, tính metrics và tổng hợp báo cáo, kiểm thử cùng đề xuất profile. |

Hồ sơ H3 trên GitHub ghi nhận bộ ứng viên và audit đang được chuẩn bị. PR #35 ghi trạng thái chờ nghiệm thu. [Tiến độ H3](https://github.com/DGiang1126/dogbreedid-cv-project/pull/34) · [Trạng thái nghiệm thu](https://github.com/DGiang1126/dogbreedid-cv-project/pull/35)

### Cách đánh giá nếu H3 tiếp tục vướng

Có thể dùng kết quả kỹ thuật Pilot-16 và gói chấm thử để review độ đúng và các lỗi nội dung ở giai đoạn phát triển. Người chấm cần ảnh pilot được cấp quyền, chú thích và rubric pilot đã rà soát. Báo số điểm theo đúng tập 16 ảnh và ghi ảnh hưởng của việc dùng một phần tập đó để chọn pipeline.

Nếu nhóm cần kết quả E14 chính thức với một cohort nhỏ hơn hoặc thay đổi thành phần, Research Protocol cho phép trình Đông Giang duyệt quy mô, phân tầng và giới hạn kết luận đã điều chỉnh. Cohort được duyệt vẫn cần audit và bộ tham chiếu chấm cùng Protocol Lock cho hai nhánh. Nếu nhóm chốt bàn giao ở phạm vi triển khai và pilot, đính kèm bảng trở ngại trên để ghi nhận các bước formal còn thiếu. [Thiết kế và audit VLM-Eval](../../research_protocol.md#31-thiết-kế-và-audit-vlm-eval)

## Cấu hình đề xuất

Pilot-16 hoàn thành trên 16 ảnh, gồm 48 câu hỏi cho mỗi nhánh. Single-pass đạt 44/48 đầu ra hợp lệ ở cả A và B. Kiểm tra đầu vào ghi nhận 48/48 cặp có cùng dữ liệu sau processor/tokenizer. Đây là kết quả kỹ thuật trên tập phát triển. [Báo cáo Pilot-16](Task08_03_Pilot16_Reduced_Scope.md)

Hai cấu hình nháp [E14-A](../../../../../configs/experiments/e14a_vlm_without_kb.yaml) và [E14-B](../../../../../configs/experiments/e14b_vlm_with_kb.yaml) giữ chung Qwen3-VL-2B-Instruct, Single-pass, profile V8, giới hạn sinh và `cnn_context=null`. E14-B dùng Knowledge Base V1 và retrieval theo phạm vi câu hỏi được khóa. E14-A để trống slot KB. Các trường chờ H3 và Protocol Lock có giá trị `null`. Đề xuất quy mô VLM-Eval là 80 ảnh và 240 câu hỏi, với quy mô thực tế xác định theo manifest đã được duyệt. [Research Protocol](../../research_protocol.md)

## Đề xuất Protocol Lock E14-A/B

Bản đề xuất dùng một hồ sơ khóa chung cho hai nhánh. H3 đang chờ bàn giao. Các thông số dưới đây là ứng viên để Đông Giang xem xét sau khi hồ sơ H3 được đối chiếu. [Research Protocol mục 8](../../research_protocol.md#8-research-protocol-lock) · [Staged Protocol Lock](../../experiment_registry.md#53-staged-protocol-lock)

### Thiết lập đề xuất

| Mục cần khóa | Giá trị đề xuất và căn cứ |
| --- | --- |
| Mô hình và pipeline | Qwen3-VL-2B-Instruct, Single-pass, sinh thuộc tính và câu trả lời tiếng Việt trong cùng lượt. Model, processor và tokenizer dùng revision `89644892e4d85e24eaac8bacfd4f463576704203`. So sánh pilot chọn Single-pass vì số đầu ra hợp lệ của nhánh yếu hơn đạt 22/24, so với 20/24 ở Multi-pass. [Báo cáo Pilot-16](Task08_03_Pilot16_Reduced_Scope.md) |
| Profile và môi trường | Profile V8 có SHA-256 `cd2c4c6c6a47c812356cb110e92c85d31d5f0e72f3e080f372b025ad4eb5b531`. Môi trường ứng viên theo pilot dùng RTX 4060 Laptop, CUDA 12.8 và BF16. Batch và concurrency đều bằng 1. Backend đọc snapshot local, xác minh từng tệp theo `QWEN_FILE_PINS` và dùng `trust_remote_code=False`. [Backend Qwen](../../../../../src/vlm/qwen_backend.py) · [Phiên bản thư viện](../../../../../requirements-vlm-assistant.txt) |
| Sinh và kiểm đầu ra | Greedy với `do_sample=False`. Giới hạn 2.048 token đầu vào tổng, 512 token KB, 512 token sinh và 120 giây mỗi lượt. Giữ prompt V8, grammar JSON và kiểm schema, trạng thái quan sát cùng allowlist nguồn của Contract 04. Seed `20261130` điều khiển thứ tự ảnh. Đảo thứ tự A/B luân phiên theo ảnh và câu hỏi. [Bộ chạy E14](../../../../../scripts/evaluate_vlm_assistant_formal.py) · [Schema sinh](../../../../../src/vlm/structured_output.py) |
| Cặp A/B | Dùng cùng ảnh và câu hỏi theo Image ID và Question ID, cùng cách xử lý ảnh, policy câu hỏi và `cnn_context=null`. Đối chiếu hash đầu vào chung sau processor/tokenizer theo từng cặp. Nhánh A dùng slot KB rỗng. Nhánh B dùng KB V1, tạo khóa truy xuất từ tên giống được nêu trong câu hỏi. Lưu trạng thái truy xuất của B cho hit, partial hit, miss, mơ hồ và lỗi. [Contract 04](../../interface_contract.md) · [Retrieval](../../../../../src/vlm/retrieval.py) |
| Hồ sơ dữ liệu | Dùng đúng VLM-Eval do H3 cấp và ghi quy mô thực tế theo manifest. Mục tiêu đăng ký là 80 ảnh, 240 câu hỏi. Dùng báo cáo audit để xác nhận quyền sử dụng và đối chiếu trùng, gần trùng trong phạm vi được duyệt. Pilot-16 cung cấp mã lượt chạy và manifest đối chiếu. Câu hỏi là đầu vào của evaluator. Rubric, nhãn và đáp án chuẩn thuộc hồ sơ chấm. [Thiết kế và audit VLM-Eval](../../research_protocol.md#31-thiết-kế-và-audit-vlm-eval) |

### Dấu vết phiên bản đang đề xuất

Các SHA-256 dưới đây xác định tệp tham chiếu của bản nháp hiện tại. Hồ sơ khóa sẽ ghi hash của các tệp thực tế dùng trong lượt formal.

| Tệp tham chiếu | SHA-256 |
| --- | --- |
| [Cấu hình nháp E14-A](../../../../../configs/experiments/e14a_vlm_without_kb.yaml) | `aac165db3fa8765325e07f3146094de4432cf7bb1dfbd7661e7671adf25c3792` |
| [Cấu hình nháp E14-B](../../../../../configs/experiments/e14b_vlm_with_kb.yaml) | `574e3e07dd85a459b750c85e60b50f05f5c79a1e8983f96fbccef3703e8cea97` |
| [Canonical class mapping](../../../../../data/metadata/class_mapping.json) | `d86b3a3a232babea289070299727d20d56b8f1607593ce1aaf8b174465690c3c` |
| [Manifest phát hành KB V1](../../../../../outputs/research/vlm/task08_04/kb_publication_manifest.json) | `7adcb27532c50dfe6e1896517071133a02b1a9593acbd1e168c4d0c066c5449b` |
| [Snapshot tri thức KB V1](../../../../../data/knowledge/vlm/breed_kb.json) | `baaa9742278ba30d27de6a73d31ac7b47f58f5b52ed171cb0f783f00d74b46f5` |
| [Mã retrieval](../../../../../src/vlm/retrieval.py) | `84ab6e67a6b673cfa19d766f501ba96377ec6f0d5bc7a07b30ad333044bc0a4a` |
| `pilot16_metrics.json` trong kho evidence Pilot-16 | `684441f3750bff93eb82fb5633d301afe46bb9054554ec854c1bda3e8ee35118` |

### Kế hoạch phân tích và nghiệm thu

- Đối sánh chính là chênh lệch VQA Accuracy **E14-B − E14-A** theo điểm phần trăm. Dùng cùng rubric cho độ đúng nội dung. Mẫu số mỗi nhánh là toàn bộ số câu hỏi đã khóa, gồm lỗi, thiếu đầu ra và câu bị policy chặn. Một lượt từ chối phù hợp rubric được tính đúng. [Quy tắc metrics E14](../../research_protocol.md#63-metrics-và-đối-chứng-ghép-cặp)
- Báo độ hợp lệ JSON/schema, độ đúng thuộc tính, hallucination kèm coverage và failure, groundedness, chất lượng từ chối và tiếng Việt theo loại câu hỏi. Dùng Citation Correctness và KB Citation Coverage cho E14-B theo rubric. Nếu duyệt báo khoảng tin cậy, lấy mẫu lại cặp theo Image ID và giữ tất cả câu hỏi của ảnh ở hai nhánh. Khóa số lần lấy mẫu và seed trước formal. [Comparison Registry](../../experiment_registry.md#32-e14-b-versus-e14-a)
- Đo riêng thời gian tải, lượt cold và các lượt warm. Báo p50/p95, số lượt đủ điều kiện tính phân vị, latency retrieval/generation, peak RAM/VRAM và số lỗi. Khóa quy ước đo, số lượt warm-up, cách tính phân vị và ngưỡng tài nguyên trên máy đích trước formal. Lưu riêng kết quả sinh bị lỗi để tính đúng mẫu số. [Efficiency benchmark](../../research_protocol.md#7-efficiency-benchmark)
- Kiệt lập gói chấm bằng Response ID và lưu bảng ghép nhánh riêng. Phân công dự kiến là Đông Giang và Thuận chấm độc lập, Đức Anh phân xử bất đồng còn lại. Tính percent agreement và Cohen’s kappa trên nhãn ban đầu, lưu nhãn cuối và căn cứ hòa giải. Đông Giang xác nhận vai trò và phiên bản rubric trước khi chấm. [Phân công chấm E14](../../../../team_tasks/24_11_task.md#ix-phân-công-human-evaluation-e14)
- Trong Pilot-16 có sáu đầu ra dừng ở 512 token khi JSON còn dang dở. Có trường hợp ảnh xe đạp nhận thuộc tính chó. Đề xuất V8 giữ các lỗi này trong evidence để nhóm đánh giá chất lượng cùng độ hợp lệ cấu trúc. Nếu review yêu cầu đổi profile, kiểm lại hai nhánh trên đầu vào phát triển được phép và cập nhật đề xuất trước khi khóa. [Phân tích lỗi Pilot-16](Task08_03_Pilot16_Reduced_Scope.md#kết-quả-tổng-hợp-pilot-16)

### Thông tin cần điền khi chốt

| Hạng mục | Dữ liệu chờ xác nhận |
| --- | --- |
| H3 từ Thuận | Revision và đường dẫn theo quyền của evaluator, hash manifest và câu hỏi, ref audit, quy mô thực tế, hash/version rubric và hồ sơ chấm do người có quyền xác minh. |
| Profile, mã nguồn và policy | Commit đã review của nhánh `feature/vlm-assistant`, hash của hai cấu hình đã khóa, hash policy câu hỏi, phiên bản mapping, KB và retrieval, máy đích và giới hạn đã được duyệt. Ghi hash đầu vào chung sau khi preflight trên projection được phép. |
| Quyết định của Đông Giang | Ref của staged Protocol Lock, tiêu chí chấm, kế hoạch benchmark và ngưỡng nghiệm thu, quyền lưu evidence và phạm vi được phép chạy. |

Hai cấu hình hiện có là bản nháp local. Sau khi nhận H3, đối chiếu các revision và hash bàn giao rồi trình hồ sơ chung để Đông Giang chốt trước khi chạy A/B. [Bảng bàn giao H3/H5](../../../../team_tasks/24_11_task.md#vii-phụ-thuộc-và-mốc-bàn-giao-h0h6)

## Kiểm tra trước khi chạy

Từ thư mục gốc dự án, dùng môi trường Task 08.03 để kiểm tra cấu hình và chạy các fixture.

```powershell
python -B scripts/evaluate_vlm_assistant.py --check-e14-configs
python -B -m pytest -p no:cacheprovider tests/vlm_foundation -q
```

- 601/601 kiểm thử Foundation đạt. Fixture E14 ghi đủ 5 câu trên mỗi nhánh với 8 lượt gọi thực tế vào backend giả lập. Một câu bị policy chặn ở mỗi nhánh trước khi gọi. Fixture giữ bản ghi từ chối, JSON lỗi, timeout, retrieval hit và miss. Kiểm tra thiếu H3, thiếu lock, sai hash và lệch đầu vào xử lý đều chặn đúng bước.
- Processor/tokenizer Qwen chạy trên ảnh RGB tự tạo 256 × 256 và câu hỏi về Siberian Husky. A dùng 1.358 token đầu vào và 0 token KB. B dùng 1.572 token đầu vào và 244 token KB. SHA-256 phần đầu vào chung trùng nhau ở hai nhánh, `c2a641a11320437e92b2b34b757b6cd5c92cae580c428815d948cfd8aff53fe0`. Phép kiểm dừng trước bước sinh câu trả lời.
- Lệnh kiểm tra tĩnh của lượt bổ sung Pilot-16 xác minh đúng 8 ảnh và 24 câu hỏi theo kế hoạch đã pin.

## Đầu vào formal và hồ sơ bàn giao

Bộ chạy [`run_formal_pair`](../../../../../scripts/evaluate_vlm_assistant_formal.py) nhận các đối tượng Contract 06 do evaluator có quyền dựng từ H3 và staged Protocol Lock. CLI `--check-e14-configs` chỉ đọc hai cấu hình nháp và cấu hình pilot tham chiếu. [Contract 06](../../interface_contract.md) · [Bảng bàn giao H3/H5](../../../../team_tasks/24_11_task.md#vii-phụ-thuộc-và-mốc-bàn-giao-h0h6)

1. Xác minh manifest, audit, câu hỏi, rubric và annotations dựa trên các pin của H3. Dùng `validate_manifest` với scope đã duyệt, rồi bind hai `TrustedRun` và `E14PairLock` cho cùng cohort. Chuẩn bị hash phần đầu vào chung trên các projection được phép theo thiết lập processor/tokenizer đã khóa.
2. Theo cấu hình và policy đã khóa, evaluator cung cấp danh sách runtime gồm `image_id`, `question_id`, `policy_mode`, `lookup_kind` và `named_mentions`. `policy_mode=null` biểu diễn câu bị chặn trước suy luận. Tên giống được lấy từ câu hỏi đã duyệt. Hàm nạp RGB thuộc evaluator và xác minh hash tệp gốc trước khi giải mã. Backend nhận ảnh RGB, câu hỏi và ngữ cảnh đã bind theo policy.
3. Lưu evidence vào kho riêng theo `<output_root>/E14-A/<run_id>/` và `<output_root>/E14-B/<run_id>/`. Giữ `run_config.yaml`, `run_events.ndjson`, `run_provenance.json`, `attempts.ndjson`, `invocations.ndjson`, `capture_metadata.ndjson` và `vqa_traces.ndjson`. Lượt formal dùng bộ đo CUDA và tiến trình đã khóa để thu VRAM/RAM. Evaluator xác thực kết quả theo Contract 06 trước khi đánh dấu hoàn thành.
4. Từ các trace đã xác thực, lập gói chấm ẩn nhánh và giữ chỉ mục Response ID ở kho evaluator. H5 cần kết quả VLM-Eval, chấm độc lập, đối chiếu bất đồng, chỉ số toàn cohort và hồ sơ đề xuất profile. [Phân công Task 08.03](../../../../team_tasks/24_11_task.md#v-task-0803--nguyễn-anh-kiệt) · [Nghiệm thu](../../acceptance_criteria.md)

## Gói chấm và tổng hợp E14

Bộ chạy lưu `review_input_hashes.json` sau khi xác thực cặp theo Contract 06. Công cụ chấm mở hai lượt đã hoàn thành trong kho của evaluator và đối chiếu hash của trace cùng invocation trước khi tạo gói chấm. Công cụ dùng cohort, rubric, quyền đọc ảnh và thứ tự xáo trộn do hồ sơ điều phối đã khóa cung cấp. [Công cụ chấm](../../../../../scripts/review_vlm_assistant.py) · [Contract 06](../../interface_contract.md#8-contract-06--evaluation-và-evidence)

1. `load_completed_review_source` nhận thư mục output của bộ chạy, `E14PairLock` và hai `TrustedRun`. `prepare_review_batch` dùng Response ID, ảnh được cấp quyền, câu hỏi và đầu ra đã qua schema để tạo gói chấm ẩn nhánh. Citation được giữ để chấm nguồn và có thể gợi ý nhánh.
2. `write_review_batch` ghi NDJSON vào hai đích do evaluator chỉ định. Reviewer nhận gói phản hồi. Evaluator giữ Response Index của toàn bộ cohort. Câu thiếu đầu ra, câu lỗi và câu bị chặn vẫn có dòng trong cohort để tính mẫu số.
3. `score_review` đối chiếu hai nhãn độc lập theo Response ID với rubric. Công cụ tính percent agreement và Cohen’s kappa trên nhãn ban đầu. Cặp nhãn `null` được báo trong số mẫu loại khỏi phép tính đồng thuận của trường tương ứng. Weighted kappa dùng ma trận do kế hoạch chấm duyệt. Kappa ghi `N/A` khi mẫu số không xác định.
4. Nếu còn bất đồng, báo `AWAITING_ADJUDICATION` cùng Response ID chờ kết luận. Sau khi có bản ghi kết luận hợp lệ, scorer áp dụng hàm ánh xạ rubric đã duyệt để tạo `ReviewGrade`. Kết quả gồm độ chính xác VQA trên toàn cohort, chênh lệch B − A, chỉ số theo loại câu hỏi, thống kê lỗi và độ trễ của các lượt trả lời hợp lệ. Hoàn thiện phần benchmark máy đích theo kế hoạch đã khóa khi chạy thực tế.

Ví dụ gọi từ kho evidence của evaluator khi đã có đối tượng bàn giao và cấu hình review do nhóm duyệt.

```python
from scripts.review_vlm_assistant import (
    load_completed_review_source, prepare_review_batch, score_review, write_review_batch,
)

source = load_completed_review_source(evidence_root, pair=pair, trusted_runs=trusted_runs)
batch = prepare_review_batch(
    source, rubric=rubric, review_image_refs=review_image_refs, shuffle_seed=shuffle_seed,
)
write_review_batch(
    batch, blinded_file=reviewer_packet_path, private_index_file=private_index_path,
)
summary = score_review(
    source, batch, reviewer_labels, adjudicated_labels,
    rubric=rubric, review_image_refs=review_image_refs, judge=map_locked_rubric,
    retrieval_required_slots=locked_lookup_slots,
)
```

Mỗi phần tử của `reviewer_labels` và `adjudicated_labels` là bản ghi tương ứng theo Contract 06. Lưu các bản ghi gốc cùng kết luận chấm trong kho theo quyền để tái tính kết quả. Các trường nội dung, thuộc tính, claims, citation và tiếng Việt nhận giá trị từ rubric đã khóa.

Kiểm tra từ bộ chạy giả lập tới gói chấm và kết quả chấm bằng lệnh sau.

```powershell
python -B -m pytest -p no:cacheprovider tests/vlm_foundation/test_formal_e14_pair.py -q
```

Fixture có 5 câu cho mỗi nhánh, 4 phản hồi hợp lệ đưa cho hai reviewer và một bất đồng có kết luận chấm. Percent agreement của fixture là 75% và Cohen’s kappa là 0,50 trước hòa giải. Phép kiểm xác nhận VQA dùng mẫu số 5 ở cả hai nhánh, kể cả câu timeout, JSON lỗi và câu bị policy chặn.

Bộ kiểm thử Foundation sau khi bổ sung công cụ chấm đạt 607/607. Kiểm thử dùng dữ liệu giả lập và cùng định dạng nhật ký với bộ chạy E14.
