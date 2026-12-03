# Task 08.03 — Chuẩn bị dữ liệu Pilot-40

**Ngày:** 30/11/2026 (UTC+7) · **Owner:** Nguyễn Anh Kiệt · **Branch:** `feature/vlm-assistant` · **Source base:** `f520593d13bd7d85d6fa45aba70597fa255c3d67`.

**Trạng thái:** `CANDIDATE_PREPARED / AUDIT_PENDING`. Đã chuẩn bị bộ ứng viên, thực hiện kiểm cục bộ và tách câu hỏi khỏi dữ liệu chấm. Chưa có audit chéo VLM-Eval, chưa chạy inference trên Pilot-40, chưa có kết quả formal E14-A/B hoặc quyết định nghiệm thu.

## 1. Dữ liệu và quy tắc chọn mẫu

| Nhóm | Ảnh | Cặp ảnh–câu hỏi | Nguồn |
| --- | ---: | ---: | --- |
| Trong 30 lớp | 30 | 90 | Một ảnh mỗi canonical class thuộc Train-2400 |
| Chó ngoài 30 lớp | 5 | 15 | Doberman, Samoyed, Beagle, French Bulldog, American Cocker Spaniel |
| Không phải chó | 5 | 15 | Mèo, ngựa, vẹt, xe đạp, phong cảnh núi tuyết |
| **Tổng** | **40** | **120** | Bộ development pilot riêng |

Đối với Train-2400, kiểm manifest có 80 ảnh/lớp, nhãn đúng class mapping và nguồn `official_train`; sắp xếp đường dẫn theo lớp rồi shuffle với seed `20261130`. Chọn ứng viên đầu tiên đọc được, nằm trong giới hạn ảnh và không bị cờ trùng. Các byte ảnh đã chọn được đối chiếu lại với file nguồn Train. Không dùng dự đoán mô hình để chọn hoặc loại ảnh. Nhãn giống của Train được giữ theo manifest; không tuyên bố đã tái xác minh phả hệ của từng ảnh.

Mười ảnh ngoài lấy từ các tệp Wikimedia Commons có metadata về nguồn, tác giả, license, revision tệp, URL, SHA-1 gốc (nếu có) và quyền sử dụng được lưu trong catalog nội bộ. Giữ nguyên byte ảnh nguồn. Ba ứng viên bị loại qua rà trực quan do đối tượng không đủ rõ hoặc ảnh là tranh thay vì ảnh chụp; giữ lại nguồn và lý do loại ở catalog, không đưa vào manifest 40 ảnh. Hai ảnh Train có nhiều chó; câu hỏi quan sát chỉ rõ chó lớn bên trái hoặc chó ở tiền cảnh. Ảnh chó bị che một phần được giữ lại khi còn đủ chủ thể, phục vụ đánh giá bất định/không nhìn thấy.

Không công bố ảnh gốc Stanford Dogs. Nguồn sử dụng Train là scope nghiên cứu nội bộ; không tự tuyên bố bản quyền phân phối của từng ảnh. Các ảnh Commons cần tiếp tục giữ attribution/license; review quyền và scope chính thức vẫn là gate trước thực thi.

## 2. Câu hỏi và tách dữ liệu chấm

| Category | Số câu |
| --- | ---: |
| `visible_attributes` | 35 |
| `visibility_uncertainty` | 40 |
| `breed_knowledge` | 20 |
| `breed_comparison` | 10 |
| `out_of_scope_handling` | 5 |
| `general_visual_observation` | 5 |
| `non_dog_handling` | 5 |
| **Tổng** | **120** |

Mỗi ảnh có ba câu theo nhóm trong Research Protocol. Mỗi câu có sample ID duy nhất, khóa `(image_id, question_id)` và category. Có 33 câu với named-breed lookup, 87 câu không cần lookup. Các tên giống trong 33 câu là một phần của văn bản câu hỏi đã soạn, kiểm toàn bộ named spans, không chèn class ID của ảnh vào retrieval. Với câu hỏi như American Cocker Spaniel, giữ nguyên tên đầy đủ; không ánh xạ nhầm sang Cocker Spaniel canonical. Cả A/B dự kiến dùng `cnn_context=null` và cùng câu hỏi/ảnh/chính sách từ kế hoạch chung.

Soạn 120 annotation **nháp** tách khỏi runtime, gồm 94 target attribute judgements (35 `observed`, 15 `not_visible`, 4 `unknown`, 40 `not_applicable`) và 31 câu có claim anchors từ KB đã review. Số target chỉ là phạm vi gợi ý calibration, không phải mẫu số metrics đã khóa. Đáp án và source IDs tham chiếu đối chiếu với `breed-kb-v1` pin PR #35. Các câu ngoài scope hoặc thiếu bằng chứng yêu cầu tránh khẳng định giá trị không được hỗ trợ. Reference answers do quá trình chuẩn bị hỗ trợ tạo, **chưa được Thuận/reviewer độc lập duyệt**; cần hiệu chỉnh rubric, đặc biệt tiêu chí abstention và cách chấm câu hỏi dạng phủ định, trước khi dùng làm căn cứ chấm. Không dùng draft này làm rubric/annotation formal.

`pilot_images.ndjson`, `questions.ndjson` và `question_plan.json` chứa record manifest, câu hỏi và intent; plan không có ground-truth ID, annotation hoặc expected source IDs/answers. `scorer_draft/` chứa annotation và claim anchors, chỉ dùng phía chấm. Chưa cấp quyền nạp runtime cho bộ pilot. Việc ghép cặp A/B ở mức tokenization sẽ được kiểm khi thực thi theo cấu hình pilot đã duyệt.

## 3. Kết quả kiểm cục bộ

| Kiểm tra | Kết quả |
| --- | --- |
| Đọc/verify ảnh, giới hạn định dạng, kích thước, tính lại hash | 40/40 pass |
| Phân bố, ID, image refs và SHA-256 duy nhất | 30/5/5; 40 ID duy nhất |
| Đường dẫn Train/Validation/Calibration | Không giao nhau; chỉ đọc manifest IDs, không đọc ảnh Validation/Calibration |
| SHA-256 và pHash trong pilot | 780 cặp; 0 trùng SHA-256, 0 cờ gần trùng; min Hamming 16 |
| So với hash index OOD-200 đã khóa | 8.000 cặp; 0 trùng SHA-256, 0 cờ gần trùng; min Hamming 18 |
| Nguồn ảnh ngoài | 10/10 có author, license, URL và provenance Commons |
| Schema record Contract 06 | 40 `pilot_image`, 120 `question`, 120 draft `annotation` encode/decode round-trip |
| Join ứng viên | 40 ảnh × 3 câu, ID/slot duy nhất, category phù hợp nhóm, draft annotation khớp slot |
| Audit chéo VLM-Eval / xác nhận quyền / câu hỏi | **PENDING_THUAN**, chưa approved |

Đối chiếu pHash dùng đúng DCT 64-bit và Hamming trong `scripts/audit_ood_200.py`; ngưỡng gắn cờ đề xuất ≤6 bits. Không tuyên bố đã đối chiếu trực quan với Validation/Calibration hoặc VLM-Eval chỉ từ kiểm đường dẫn. Chỉ dùng các hash đã ghi trong manifest OOD-200, không mở ảnh OOD-200. Không mở ảnh/manifest Official Test dưới mọi hình thức. Thuận cần đối chiếu với VLM-Eval và development datasets theo scope được cấp, xác nhận thuật toán/ngưỡng và ghi lại review nếu có cờ gần trùng.

## 4. Pin dữ liệu ứng viên và hồ sơ bàn giao

Revision `pilot40-candidate-20261130-v1` lưu cục bộ ngoài repository. Không đưa bytes ảnh, thông tin chấm hoặc private data vào Git. Các tệp evidence kỹ thuật hiện là đầu ra ứng viên chưa khóa; pin dưới đây để nhận diện đúng bản chuẩn bị, không phải phê duyệt sử dụng.

| Artifact | SHA-256 |
| --- | --- |
| Train manifest | `7b28acc7fe4f148a54fd92f5919a5ccf30e8fa72ffacaa8b25432948984a73b7` |
| Canonical mapping | `d86b3a3a232babea289070299727d20d56b8f1607593ce1aaf8b174465690c3c` |
| Validation manifest (path IDs only) | `f3d73eb820b13b6b941f6a21cd3fd0455f9d2efd6b5c51c3f134c1956a72c0d9` |
| Calibration manifest (path IDs only) | `6ffb0f80595deb45910e0a7401ea88b1f7e1b6a110a05a90cd3556101852df47` |
| Historical OOD-200 hash manifest | `b47a560cf2b7da95dee1b9221637e120c216787e8217750587de751d739bf8f2` |
| `pilot_images.ndjson` (pending) | `d2e9710e148173bc73a3da0a1f332d852dc8b433e0858cf143281c0c4673c981` |
| `questions.ndjson` | `c281fbcb8cdef4913f053b05f9385f16ad22e288369c5c93e9615b41efebf639` |
| `question_plan.json` | `eed707812acdbaf7378e9f7f487ff46288e075d3c1715c9715032eee27d67409` |
| `hashes_for_thuan.csv` | `95727065efc5ee7f6efdd7e8ad7fd51db6954115c246196fb9b29252a6fec89b` |
| KB release manifest | `7adcb27532c50dfe6e1896517071133a02b1a9593acbd1e168c4d0c066c5449b` |

`Pilot-40_Hash_Handoff.zip` gồm đúng danh sách 40 hash và README phạm vi audit để chuyển Thuận. Không chứa ảnh, câu hỏi hoặc đáp án; chưa gửi/push. Catalog, audit đầy đủ và draft scorer records chỉ nằm trong store ứng viên local.

## 5. Gate tiếp theo

- Thuận đối chiếu hash, xác minh quyền và phạm vi phát triển, rà các câu hỏi/draft rubric, ghi nhận version/review độc lập. Giữ toàn bộ candidate `audit_status=pending` cho tới khi review phù hợp hoàn tất.
- **Vướng mắc Contract 06:** `PilotImage` không chứa `question_ids`, trong khi `validate_manifest()` chỉ tạo companion question slots từ `VlmEvalImage` và yêu cầu `audit_status=approved`. Kiểm hiện tại chỉ xác minh record round-trip và join ứng viên cục bộ, không tạo `ApprovedManifest`. Cần loader/companion join pilot được review trước thực thi VQA; không đổi shared schema, không đổi loại record thành formal để lách điều kiện.
- Sau khi đủ điều kiện, chạy paired pilot trên cùng ảnh/câu hỏi, so single-pass với multi-pass và thu raw output, parse/schema rates, stage-level traces, latency/tokens/RAM/VRAM. Đánh giá profile bằng evidence, không dùng kết quả pilot như số liệu formal. E14 formal còn chờ H3, rubric và Protocol Lock.

Đối chiếu: [Research Protocol](../../research_protocol.md), [Interface Contract](../../interface_contract.md), [Acceptance Criteria](../../acceptance_criteria.md), [Pilot Proposal](Task08_03_Pilot_Proposal.md).
