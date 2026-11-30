# Task 08.03 — Knowledge Base V1 / native F2 integration checks

**30/11/2026 (UTC+7)** · Nguyễn Anh Kiệt · source base `f520593d13bd7d85d6fa45aba70597fa255c3d67` · `feature/vlm-assistant`.

**Scope:** kiểm kỹ thuật local với Knowledge Base V1, tokenizer Qwen native, ảnh RGB tổng hợp và câu hỏi development fixture. Không dùng ảnh thật, VLM-Eval, Official Test, protected artifacts hoặc scorer-only annotations. Không phải kết quả E14 hoặc H5 acceptance.

## 1. Verified KB release và caller boundary

- `breed-kb-v1`, 30 canonical classes, 95 claim (20 direct + 75 with scope), 32 nguồn runtime approved và 4 chỉ dùng design. KB vocabulary `kb-morphology-v1` 12 ID; Visual Observation Contract 04 vẫn chỉ có 8 ID. Thuộc tính `breed_size`, `head_shape`, `facial_hair`, `coat_fullness` không được coi là structured observation.
- Pin độc lập từ [PR #35](https://github.com/DGiang1126/dogbreedid-cv-project/pull/35) của trưởng nhóm, đã merge vào integration:
  - Manifest: `7adcb27532c50dfe6e1896517071133a02b1a9593acbd1e168c4d0c066c5449b`
  - KB: `baaa9742278ba30d27de6a73d31ac7b47f58f5b52ed171cb0f783f00d74b46f5`
  - Canonical mapping: `d86b3a3a232babea289070299727d20d56b8f1607593ce1aaf8b174465690c3c`
- `load_assistant_knowledge()` nhận pin do caller cung cấp, không tự tin cậy hash lấy từ manifest. Kiểm SHA-256 manifest, source approval/evidence, KB, design và mapping; đối chiếu leader authority, reviewed candidate pins, vocabulary, claim scope/value/source/notes, source review refs và cả 95 claim bindings. Chỉ truyền runtime reviewed refs vào loader của Thuận, không tự approve source từ nội dung KB. Không load Prompt Banks vào assistant.
- `AssistantKnowledgeClient` dùng `retrieve_knowledge()` và `validate_retrieval_result()` của Thuận, giữ nguyên context và source_ids; `AssistantRequest`/scope được validate lại trước khi model call. Truy xuất theo đúng native tokenizer và revision trong profile. E14-A bỏ KB; E14-B giữ pin/version/status kể cả miss/ambiguous/error/not_applicable. Không tự chuyển đổi B sang A. Development caller hiện từ chối formal binding nếu chưa có evaluator/lock được xác minh riêng.

## 2. F2: câu hỏi nêu tên, ngoài phạm vi và CNN fallback

Caller xác nhận `LookupIntent` (named breeds, image-only, unresolved hoặc not-needed), cung cấp toàn bộ cụm tên giống xuất hiện trong câu hỏi. Kiệt kiểm Unicode NFC/casefold, word boundary và span, phát hiện cụm không thuộc exact alias set rồi truyền nguyên cụm vào `unresolved_mentions`; không thay bằng alias con. Tất cả alias xuất hiện trong câu cần được phủ bởi span caller xác nhận; nếu chưa xác nhận thì chặn trước call, không chọn lớp tùy ý. Offline explicit IDs chỉ được dùng nếu có tên không mơ hồ trong chính câu hỏi (không lấy nhãn chấm).

Đây là ranh giới caller đã quy định trong [H2 handoff của Thuận](https://github.com/DGiang1126/dogbreedid-cv-project/pull/34#issuecomment-7166391191), không phải hệ NLP nhận biết hết mọi tên giống ngoài 30 lớp. Với tên ngoài phạm vi có alias con, caller/evaluator cần khai cụm đầy đủ; E15 sở hữu chuyển câu hỏi giao diện thành intent được phép. `image_only` chỉ bật bởi caller xác nhận, không suy từ việc không tìm thấy alias. Runtime OOD/E7/không có CNN ACCEPT không được cấp breed context; observation_only bỏ ID CNN và không lookup.

## 3. Contract tests và native budget

| Suite | CUDA proposal | CPU environment |
| --- | ---: | ---: |
| Foundation và Task 08.03 | **554 passed** | **554 passed** |

Gồm 443 test Foundation ban đầu, 71 test assistant stage 3 và 40 test KB integration mới. Negative fixtures kiểm sửa manifest (kể cả tự tính hash mới), approval, KB, mapping, source evidence/design, thiếu artifact, sai tokenizer revision, target không có trong câu, span thiếu, explicit ID từ ngoài câu, nguồn ngoài allowlist, timeout/error policy và formal gate.

Native profile `bed510bd0d8b052572c510261339a28de66b90cb851beabbf960bc6a7b4c9264`, Qwen revision `89644892e4d85e24eaac8bacfd4f463576704203`, KB budget 512 token. Các case dưới đây đã bind qua loader thực và prepare bằng processor thật, không gọi model với ảnh thật:

| Case | Retrieval status | Resolved IDs / candidates | KB tokens | Omitted attributes |
| --- | --- | --- | ---: | ---: |
| NFD "CHÓ HUSKY SIBERIA, Border Collie và Collie" | hit | 2, 23, 21 | 458 | 2 |
| Poodle | ambiguous | candidates 6, 7, 8 | 0 | 0 |
| Husky | ambiguous | candidates 0, 2 | 0 | 0 |
| American Cocker Spaniel | miss | —; không gán ID 17 | 0 | 0 |
| American Cocker Spaniel và English Cocker Spaniel | partial_hit | 17; giữ miss cụm American | 237 | 0 |
| Samoyed và Border Collie | partial_hit | 23; giữ miss Samoyed | 158 | 0 |
| Không cần lookup / observation_only | not_applicable | — | 0 | 0 |
| Image-only đã xác nhận với CNN ACCEPT Golden Retriever | hit | 24 | 168 | 0 |
| Doberman được nêu tên, CNN ACCEPT Golden Retriever | miss | —; không fallback 24 | 0 | 0 |

Native negative tests: alias chưa được xác nhận / image-only sai scope trả INVALID_INPUT; OOD_REJECT xin breed context trả POLICY_BLOCKED. Không dispatch model.

Native small-budget tests với hai profile proposal tạm:

| Budget | Question | Status | Used | Omitted | Resolved IDs |
| ---: | --- | --- | ---: | ---: | --- |
| 1 | Collie và Border Collie | miss | 0 | 6 | 21, 23 |
| 116 | Collie và Border Collie | partial_hit | 116 | 5 | 21, 23 |

Budget 116 là số token thật của claim đầu tiên của Collie với role/delimiter/source refs. Giữ nguyên một claim hoàn chỉnh, nguồn `fci-156`, `fci-296`; không cắt giữa claim, giữ resolved miss của Border Collie. Không silent truncate input chung. Fault fixture cho tokenizer lỗi ghi retrieval_error với pin B và context rỗng.

## 4. Qwen native end-to-end với KB V1

Ảnh tổng hợp đỏ 256 × 256. Câu hỏi: "Theo kiến thức về giống Miniature Poodle, bộ lông điển hình như thế nào? Không nhận định giống trong ảnh. Nếu dùng dữ liệu KB hãy ghi ID nguồn."

Cùng RGB, question, profile, operation, policy, cnn_context=null và prompt; chỉ dedicated KB message thay đổi. Native hash token chung và processed image ở cả hai điều kiện:

`deee4d5f7c0b66fa17ecc7a5bf7c2f0d5759cf43d002c02b590cf1677ede924a`

| Technical condition | Input tokens | KB token count | Parse/schema | Generation (ms) | E2E (ms) | Peak allocated VRAM (MiB) |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Without KB | 804 | 0 | ok/valid | 4.817,15 | 10.420,86 (cold) | 4.296,23 |
| With KB V1 | 1.026 | 252 | ok/valid | 4.621,36 | 4.628,09 (warm) | 4.388,07 |

Raw without KB:

```json
{"attributes":[],"answer_vi":"Không có chó trong ảnh","disposition":"abstained","uncertainty":"low","abstention_reason":"Không có chó trong ảnh","source_ids":[]}
```

Raw with KB V1:

```json
{"attributes":[],"answer_vi":"Lông xoăn dày hoặc bện dây","disposition":"answered","uncertainty":"unspecified","abstention_reason":null,"source_ids":["fci-172","akc-poodle"]}
```

Hai source IDs do model sinh đều đúng allowlist từ context và cùng hỗ trợ claim coat_texture của Miniature Poodle trong KB đã review. Đây là minh chứng hoạt động end-to-end, **không** suy ra hiệu quả tổng thể của KB, E14 accuracy hoặc kết luận latency A/B (cold/warm khác điều kiện). Kết quả nghiên cứu cần cohort đã audit/lock và human rubric.

## 5. Tái lập và file evidence

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTEST_ADDOPTS = ''
$env:PYTEST_PLUGINS = ''
& 'D:\codex-envs\dogbreedid-task08-vlm\Scripts\python.exe' -B -m pytest --noconftest -o addopts= -p no:cacheprovider -q tests/vlm_foundation

$env:HF_HOME = 'D:\codex-envs\dogbreedid-task08-cache\hf'
$model = 'D:\codex-envs\dogbreedid-task08-cache\models\Qwen3-VL-2B-Instruct-89644892'
& 'D:\codex-envs\dogbreedid-task08-vlm\Scripts\python.exe' -I -B -u -X utf8 scripts/verify_vlm_retrieval.py --model-dir $model --require-success
```

Local file hashes tại lượt kiểm:

| File | SHA-256 |
| --- | --- |
| assistant_knowledge.py | `2e84561744cb519e71c1de9db0b868d0debc97ed61e152f28cbb4d764b163702` |
| qwen_backend.py | `395c5a544c0ee08648bc3965d68e17795bda4d02a5c0e4b7e499820f8967f95b` |
| verify_vlm_retrieval.py | `6b73942d5c3b23959ffda1e659b83217f8a8ef6ae36b5b368ca681b18debd762` |
| test_assistant_knowledge.py | `30095926b9d058f7bed637d404c51a68c56bf5d4ba3eed7ddc0254dacb22ab49` |

**H2 / AC-0803-05:** native implementation và caller F2 đã xác minh kỹ thuật. Reviewer/trưởng nhóm quyết định acceptance chính thức. Chưa chọn pipeline E14, chưa có Pilot-40 manifest và audit, chưa chạy formal hoặc chấm H3. Bước tiếp theo chuẩn bị 40 ảnh, 120 cặp ảnh–câu hỏi theo [Pilot Proposal](Task08_03_Pilot_Proposal.md). Không chỉnh KB/retrieval code của Thuận, Prompt Banks, CNN, Gradio hoặc shared contracts. Chưa push GitHub.
