# Quy trình dữ liệu và gán nhãn (phần Hiển)

Tài liệu này ghi quy ước dùng cho dữ liệu trong `data/*.jsonl`. Dữ liệu được đưa vào báo cáo phải giữ nguồn, giấy phép, cấu hình tiền xử lý và manifest khóa tập đi cùng.

## Quyền sử dụng và nguồn dữ liệu

Kiểm tra metadata của trang nguồn trước khi tải. Ngày kiểm tra các trang dưới đây: 2026-12-15. Metadata có thể đổi; lưu URL, ngày kiểm tra và giấy phép cụ thể vào báo cáo cho mỗi lần tạo tập.

| Nguồn | Mục đích dự kiến | Trạng thái và điều kiện |
|---|---|---|
| [`ura-hcmut/VSEC`](https://huggingface.co/datasets/ura-hcmut/VSEC) | Đánh giá sửa chính tả tiếng Việt | Bản trên Hugging Face ghi CC BY-NC-ND 4.0 và yêu cầu trích dẫn bài báo. Chỉ dùng theo điều khoản phi thương mại; không phân phối bản sao đã chuyển đổi hoặc biến đổi. Không commit dữ liệu VSEC hay bản dự đoán gắn với câu gốc vào repo công khai. |
| [Cambridge Write & Improve + LOCNESS](https://www.cl.cam.ac.uk/research/nl/bea2019st/) | Nguồn tiềm năng cho tiếng Anh theo kế hoạch môn học | W&I yêu cầu thỏa thuận cấp phép cho nghiên cứu/giáo dục phi thương mại. LOCNESS giới hạn phi thương mại, yêu cầu ghi công CECL và cấm phân phối lại nếu chưa được cho phép. Chỉ tải sau khi người dùng/nhóm chấp nhận điều khoản và được cấp quyền; không commit corpus. Xem thêm [điều kiện LOCNESS](https://www.learnercorpusassociation.org/resources/tools/locness-corpus/). |
| [VGEC](https://vlsp.org.vn/vi/node/216) | Nguồn tiềm năng cho ngữ pháp/cấu trúc tiếng Việt | Trang VLSP mô tả dữ liệu cặp câu và có biểu mẫu đăng ký, nhưng trang công khai không nêu giấy phép phân phối. Cần hỏi ban tổ chức về quyền sử dụng, lưu trữ và chia sẻ trước khi nhập dữ liệu. |

Trang Hugging Face là metadata do nhà phát hành cung cấp, không thay thế việc kiểm tra điều khoản đi kèm bản tải. Nếu điều khoản mâu thuẫn hoặc không rõ, tạm dừng dùng nguồn đó và dùng tập do nhóm tự soạn, có người rà.

## Định dạng chuẩn

Mỗi dòng UTF-8 JSONL trong `data/*.jsonl` có các trường:

```json
{"id":"unique-id","group":"source-document-or-sentence-id","lang":"vi","split":"train","error":"spelling","source":"Câu có lỗi.","target":"Câu đã sửa.","origin":"dataset-or-author-version"}
```

- `id` định danh duy nhất cho cặp câu; `group` định danh tài liệu/câu gốc và mọi biến thể của nó.
- `lang` chỉ nhận `vi` hoặc `en`; `split` chỉ nhận `train`, `dev` hoặc `test`.
- Chuẩn hóa văn bản về Unicode NFC và khoảng trắng đơn khi so trùng. Không tự động xóa dấu câu, chữ hoa, số, tên riêng hoặc dấu tiếng Việt trong câu lưu.
- `source` là đầu vào, `target` là một đáp án đã được người gán nhãn chấp nhận. Câu đúng phải có `error=clean` và `source` bằng `target` sau chuẩn hóa. Câu có lỗi phải có hai vế khác nhau.
- Không suy ra nhãn lỗi chỉ từ việc hai câu khác nhau. Với dữ liệu không đủ thông tin, yêu cầu người gán nhãn phân loại trước khi thêm vào tập chuẩn.
- `origin` ghi bộ dữ liệu/phiên bản hoặc mã người soạn; không ghi thông tin cá nhân của người viết câu.

## Hướng dẫn gán nhãn

1. Đọc cả câu và giữ nguyên ý định, thực thể, con số, thời gian và giọng điệu của người viết.
2. Sửa ít nhất có thể để tạo câu tự nhiên, đúng ngôn ngữ. Không viết lại câu chỉ để đổi phong cách.
3. Chọn nhãn theo lỗi chính mà bản sửa xử lý:
   - `spelling`: chính tả, dấu thanh/dấu phụ, gõ nhầm, thiếu dấu hoặc sai dạng từ do chính tả.
   - `grammar`: hình thái, hòa hợp chủ-vị, từ chức năng, lặp/thừa/thiếu từ cục bộ.
   - `structure`: trật tự thành phần, cấu trúc mệnh đề, quan hệ liên kết hoặc cần viết lại một cụm/câu để đúng cấu trúc.
   - `clean`: câu đã đúng và cần giữ nguyên.
4. Nếu một câu có nhiều lỗi, chọn lỗi chính theo thay đổi tối thiểu cần thiết. Ghi câu đó để rà soát kép thay vì tự tạo thêm nhãn không thống nhất.
5. Với cấu trúc có nhiều cách sửa hợp lệ, chấp nhận mọi đáp án giữ nguyên nghĩa và đúng ngữ cảnh; đánh dấu bất đồng để hai người cùng phân xử. Không coi khác biệt văn phong là lỗi.
6. Người thứ hai rà mẫu tiếng Việt và mọi trường hợp bất đồng. Trước khi khóa tập cuối, hai người rà toàn bộ câu `clean`, tên riêng, số liệu và câu có nhiều đáp án.

## Chia và khóa tập

- Chia theo tài liệu hoặc câu gốc trước khi tạo lỗi nhân tạo/paraphrase. Mọi biến thể cùng `group` ở chung một split.
- Chuẩn hóa NFC + khoảng trắng đơn, rồi dò trùng cả `source` lẫn `target` theo ngôn ngữ trên toàn bộ file train/dev/test. Trùng xuyên split phải được xử lý trước khi huấn luyện.
- Chỉ dùng train để học tham số/bảng từ hoặc quy tắc. Dev dùng để lựa chọn quy tắc và cấu hình. Không sửa quy tắc sau khi xem test.
- Test giữ riêng; khóa hash dữ liệu cùng số bản ghi trước khi đánh giá. Lệnh kiểm tra/khoá:

```powershell
python freeze_splits.py freeze data/splits.lock.json data/pilot.jsonl data/stability_train.jsonl data/stability_context.jsonl data/stability_variants.jsonl data/stability_final.jsonl
python freeze_splits.py verify data/splits.lock.json
```

Manifest hiện tại ghi rõ `stability_final.jsonl` là dev theo trường `split`; tập test được khai báo trong `pilot.jsonl` chỉ có 4 câu. Vì vậy kết quả hiện có chỉ là thí điểm, không đại diện cho hiệu năng tổng quát. Không đổi nhãn split chỉ để gọi dev là test.

## Bộ luật và thống kê

`rule_baseline.py` là đối chứng dễ kiểm tra, giới hạn ở một số mẫu lỗi có trong tập thí điểm. Không coi nó là bộ kiểm tra ngữ pháp tổng quát. Chạy trên dev/test và thống kê theo ngôn ngữ, split, loại lỗi bằng:

```powershell
python evaluate_rules.py data/pilot.jsonl data/stability_final.jsonl --output results/rule-baseline.json
```

Báo số mẫu cùng exact match, precision/recall/F0.5 chỉnh sửa và số câu đúng bị đổi. Luôn giữ tử số/mẫu số; nếu một nhóm không có câu thì ghi `n=0`, không suy luận từ tỷ lệ. Kết quả file này bao gồm cả dev và test theo đúng nhãn đã khóa; chỉ dùng test làm kết quả cuối và dev để điều chỉnh luật.

## Tình trạng tập cục bộ

Tại thời điểm tạo manifest, năm tệp chuẩn có 460 dòng: 436 train, 20 dev và 4 test (tiếng Việt có 216 train, 10 dev, 2 test; tiếng Anh có 220 train, 10 dev, 2 test). Kiểm tra gộp không thấy câu trùng xuyên split. Các câu trong những tệp này là pilot/soạn tay và synthetic; chúng chưa phải tập độc lập đủ lớn để kết luận chất lượng.
