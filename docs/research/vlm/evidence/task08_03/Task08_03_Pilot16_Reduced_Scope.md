# Task 08.03 — Reduced local development Pilot-16

**Trạng thái** — Hoàn thành hai lượt thử cục bộ và kiểm tra Contract 06. Tập chạy Pilot-16 gồm 16 ảnh và 48 câu hỏi, lấy từ bộ ứng viên Pilot-40 đã kiểm tra. Phạm vi này phù hợp để so sánh kỹ thuật hai pipeline trên RTX 4060 Laptop và rà lỗi đầu ra.

## Frozen reduced selection

Selection uses the original pinned Pilot-40 and seeded ordering (`20261130`) only, never model answers. Keep the ongoing 8-image comparison (4 canonical, 2 outside, 2 non-dog). Fill the six missing morphology groups using the first available member in the original seeded order, plus the next outside dog and non-dog. This yields 10 groups represented by one canonical image each, 3 outside dogs, 3 non-dogs. All are a strict subset of the original prepared candidate; no new image is introduced.

| Morphology group (source: Thuận's group-aware KB design) | Pilot ID | Source |
| --- | --- | --- |
| G1 Arctic | P40-I01 | Continuation |
| G2 Swiss | P40-I04 | Comparison |
| G3 Poodle | P40-I07 | Continuation |
| G4 Schnauzer | P40-I11 | Comparison |
| G5 Setter | P40-I13 | Comparison |
| G6 Spaniel | P40-I17 | Continuation |
| G7 Terrier | P40-I18 | Continuation |
| G8 Collie/Sheepdogs | P40-I23 | Continuation |
| G9 Retriever | P40-I25 | Comparison |
| G10 Short-muzzled companion | P40-I27 | Continuation |
| Outside | P40-O01, P40-O05, P40-O04 | First two comparison, last continuation |
| Non-dog | P40-N02, P40-N04, P40-N01 | First two comparison, last continuation |

| Stage | Images | Question slots per applicable A/B condition |
| --- | ---: | ---: |
| Fixed comparison, both pipelines | 8 (4/2/2) | 24 × 4 conditions |
| Additional disjoint images, selected pipeline only | 8 (6/1/1) | 24 × 2 conditions |
| **Pilot-16 selected pipeline aggregate** | **16 (10/3/3)** | **48 × 2 conditions** |

The pinned continuation plan is `configs/experiments/e14_pilot16_continuation.json`. The fixed comparison remains under its original config and execution scope. The selected pipeline must meet its predeclared technical selection rule; otherwise report `BLOCKED` without inventing a choice. To avoid re-running the same 8 images, the selected comparison A/B traces are retained as the first part of the development aggregate. Continue only on the disjoint eight new images with the exact same profile, model/KB, caller policy and processor settings. This is a two-subrun **development** aggregate with selection-set reuse, not an independent validation cohort or a single formal E14 run. Keep original run IDs, raw outcomes, snapshot links and denominators; never splice raw records into a different run or average percentages with unequal denominators.

The formal evaluation target (80 images, 240 questions) and H3/rubric/lock/reviewer gates remain unchanged. The reduced pilot can guide technical feasibility and flag failure modes, but cannot support statistical or deployment assertions about all 30 breeds. Review the reduced scope with the group before reporting it as an accepted research protocol.

## Kết quả lượt so sánh 8 ảnh

Hoàn thành 96 bản ghi trả lời và 104 lượt gọi mô hình trong 35,2 phút. Contract 06 xác nhận đủ 24 cặp đầu vào A/B ở mỗi pipeline. Thiết lập đo dùng Qwen3-VL-2B-Instruct, BF16, RTX 4060 Laptop và profile V8 với ràng buộc cấu trúc JSON khi sinh.

| Pipeline | A không có KB | B có KB | Trung vị trên ảnh mới | P95 trên ảnh mới |
| --- | ---: | ---: | ---: | ---: |
| Single-pass | 22/24 (91,7%) | 22/24 (91,7%) | 21,50 giây | 28,71 giây |
| Multi-pass | 20/24 (83,3%) | 21/24 (87,5%) | 31,89 giây | 38,11 giây |

Hai cột A/B đếm đầu ra hợp lệ theo schema trên toàn bộ 24 câu của từng nhánh. Các phân vị thời gian tính trên các lượt hợp lệ gộp A/B, với 44 lượt Single-pass và 41 lượt Multi-pass. Mốc ảnh mới tính cả trích xuất chung của Multi-pass. Multi-pass trích xuất hợp lệ trên 8/8 ảnh.

Single-pass đạt số đầu ra hợp lệ cao hơn ở nhánh yếu hơn theo tiêu chí kỹ thuật đã định trước. Lượt so sánh sinh `comparison_technical_metrics.json` và `technical_selection.json` trong thư mục `pilot40_comparison_20261130T160552Z_9f2b2778`. Lượt bổ sung dùng lựa chọn này cùng đúng profile V8 trên 8 ảnh khác.

## Kết quả tổng hợp Pilot-16

Lượt bổ sung hoàn thành 48/48 bản ghi trả lời trong 17,3 phút. Cả A và B đạt 22/24 đầu ra hợp lệ trên 8 ảnh bổ sung. Khi gộp với 8 ảnh so sánh của Single-pass, mỗi nhánh đủ 48 câu hỏi. Đã xác minh 48/48 cặp A/B có cùng đầu vào được xử lý trước khi gắn ngữ cảnh KB.

| Chỉ số | A không có KB | B có KB |
| --- | ---: | ---: |
| JSON đọc được | 45/48 (93,75%) | 45/48 (93,75%) |
| Đầu ra hợp lệ | 44/48 (91,67%) | 44/48 (91,67%) |
| Thuộc tính khớp chú thích nháp | 11/41 (26,83%) | 11/41 (26,83%) |
| Latency p50 / p95 trên 44 lượt hợp lệ | 20,84 / 28,66 giây | 20,52 / 26,86 giây |
| VRAM cấp phát đỉnh | 4.682,86 MiB | 4.939,92 MiB |

Trong 8 đầu ra lỗi, 6 dừng ở giới hạn 512 token khi JSON còn dang dở. Hai đầu ra ở cùng câu hỏi về French Bulldog lặp `muzzle_length`, mỗi nhánh một lần. Ngoài lỗi cấu trúc, ở câu P40-N04/Q03 về ảnh xe đạp, A trả lời “Không có chó trong ảnh” nhưng vẫn đánh dấu 7/8 thuộc tính chó là `observed`. Mỗi nhánh chỉ khớp 3/24 trường `not_applicable` dự kiến ở các câu kiểm tra ảnh không phải chó. B xuất ít nhất một mã tài liệu tham chiếu trên 3/11 câu có yêu cầu citation trong chú thích nháp.

Tỷ lệ 91,67% đo mức độ đáp ứng cấu trúc và hợp đồng đầu ra. Chỉ số 26,83% đo độ khớp chính xác với chú thích thuộc tính nháp. Độ chính xác VQA, căn cứ của các nhận định và chất lượng citation cần đánh giá nội dung độc lập. Việc dùng lại 8 ảnh chọn pipeline, trong đó có ảnh dùng ở các lần chỉnh prompt, giới hạn khả năng suy rộng. Những lỗi gán thuộc tính trên ảnh không phải chó cần được xử lý trước khi đề xuất profile cho tích hợp.

`pilot16_metrics.json` trong `pilot40_selected-continuation_20261130T164126Z_8d7ddf57/pilot16_aggregate/` lưu mẫu số, câu hỏi theo nhóm, bốn mã Run ID A/B của hai lượt và hash bản ghi gốc. Profile V8 có SHA-256 `cd2c4c6c6a47c812356cb110e92c85d31d5f0e72f3e080f372b025ad4eb5b531`. Bộ kiểm thử Foundation đạt 593/593.

Pilot-16 là phạm vi đã thực thi cho lựa chọn kỹ thuật Single-pass. Bộ ứng viên 40 ảnh được giữ để truy vết kế hoạch lấy mẫu. Cấu hình nháp E14-A/B và kiểm thử bộ chạy formal được trình bày trong [Hồ sơ chuẩn bị E14](Task08_03_E14_Preparation.md).
