# ViEnTransformerProofreading

Hiệu đính câu tiếng Việt và tiếng Anh bằng **mT5-small**. Người dùng chọn ngôn ngữ, nhập một câu và nhận lại câu đã sửa trong cùng ngôn ngữ. Ví dụ, với đầu vào tiếng Việt `Trang sẻ ở lại đến trưa.`, checkpoint hiện tại trả về `Trang sẽ ở lại đến trưa.`

Đây là phần mô hình và suy luận của bài tập lớn môn Xử lý ngôn ngữ tự nhiên. Repo cung cấp công cụ dòng lệnh, hàm Python để tích hợp, dữ liệu thử nghiệm và mã tái tạo kết quả. Trên bộ kiểm tra tự soạn gồm 16 câu, checkpoint `constrained-varied` khớp đáp án **14/16** và sửa nhầm **1/8** câu vốn đúng.

## Chạy thử

Chạy các lệnh từ thư mục gốc của repo. Nếu máy đã có môi trường `.venv` và checkpoint `artifacts/constrained-varied/`, có thể thử ngay:

```bash
source .venv/bin/activate
python predict.py artifacts/constrained-varied vi "Trang sẻ ở lại đến trưa."
python predict.py artifacts/constrained-varied en "Could you chek my notes?"
```

Đầu ra lần lượt là:

```text
Trang sẽ ở lại đến trưa.
Could you check my notes?
```

**Khi dùng một bản clone mới**, hãy cài môi trường bên dưới. Thư mục `artifacts/` được Git bỏ qua. Để dùng checkpoint đã huấn luyện, sao chép **cả thư mục** `constrained-varied/` từ máy huấn luyện vào `artifacts/`, gồm trọng số, cấu hình, tokenizer và `edits.json`. Nếu chỉ có mã nguồn, làm theo mục [Tái tạo checkpoint](#tái-tạo-checkpoint).

## Cài đặt

Môi trường đã chạy thử dùng Python 3.11.9 trên macOS Intel và CPU. Các script tự chọn CUDA khi PyTorch nhận diện được GPU. Lệnh dưới đây dùng cho shell trên macOS hoặc Linux.

```bash
git clone https://github.com/kreitab2812/ViEnTransformerProofreading.git
cd ViEnTransformerProofreading
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.2.2 transformers==4.48.3 sentencepiece==0.2.0 \
  protobuf==5.29.6 numpy==1.26.4 huggingface_hub==0.36.2
python validate_data.py data/pilot.jsonl
```

Lệnh cuối kiểm tra tệp mẫu và in số bản ghi theo ngôn ngữ, theo tập. Kết quả mong đợi là 20 bản ghi hợp lệ, mỗi ngôn ngữ có 6 câu train, 2 câu dev và 2 câu test.

## Mô hình sửa câu như thế nào?

Trong quá trình huấn luyện, chương trình so sánh từng câu gốc với đáp án để rút ra các cặp thay thế theo ngôn ngữ. Khi nhận câu mới, hệ thống tạo các phương án gồm câu ban đầu và các câu có thể tạo bằng **một lần sửa một đoạn**. Ví dụ, nếu đã học cặp `sẻ → sẽ`, hệ thống có thể xét cả hai cách viết khi từ `sẻ` xuất hiện trong đầu vào.

Nếu có nhiều phương án, mT5 nhận câu có tiền tố `proofread vi:` hoặc `proofread en:` và sinh lần lượt các token hợp lệ. Nếu chỉ có câu ban đầu, hệ thống trả lại ngay câu đó. Vì vậy, việc giữ nguyên một câu có thể do mô hình chọn giữ nguyên hoặc do bộ sinh phương án chưa tìm được phép sửa phù hợp. Lỗi cần nhiều chỉnh sửa độc lập và cách viết mới ngoài dữ liệu train là hai giới hạn của phiên bản này.

### Gọi từ Python

Khởi tạo một lần khi ứng dụng bắt đầu, sau đó dùng lại cùng đối tượng cho các yêu cầu:

```python
from predict import Proofreader

proofreader = Proofreader("artifacts/constrained-varied")
corrected = proofreader.correct("Could you chek my notes?", "en")
print(corrected)
```

Hàm trả về chuỗi câu kết quả. Giao diện có thể so sánh chuỗi này với đầu vào để đánh dấu phần sửa. Câu rỗng hoặc mã ngôn ngữ ngoài `vi`, `en` sẽ gây `ValueError`.

## Dữ liệu

Mỗi dòng JSONL chứa một bản ghi UTF-8. Ví dụ lấy từ [tập pilot](data/pilot.jsonl):

```json
{"id":"p01","group":"g01","lang":"vi","split":"train","error":"spelling","source":"Tôi sẻ gửi thư.","target":"Tôi sẽ gửi thư.","origin":"pilot-authored-v1"}
```

`source` là câu đầu vào, `target` là đáp án tham chiếu, `origin` ghi nguồn. `id` định danh từng bản ghi, còn `group` nhóm các biến thể liên quan để giữ chúng trong cùng một tập. Nhãn `error` nhận các giá trị `spelling`, `grammar`, `structure` và `clean`. Với một câu đúng, đáp án giữ nguyên đầu vào.

| Tệp | Số câu | Vai trò |
|---|---:|---|
| [pilot.jsonl](data/pilot.jsonl) | 20 | 12 train, 4 dev, 4 test. Mỗi tập chia đều hai ngôn ngữ. |
| [stability_train.jsonl](data/stability_train.jsonl) | 102 | Bổ sung câu tự soạn theo hiện tượng lỗi và câu đúng cho giai đoạn đầu. |
| [stability_context.jsonl](data/stability_context.jsonl) | 30 | Bổ sung ngữ cảnh tiếng Việt, gồm cả cách dùng đúng của “sẻ” và “sữa”. |
| [stability_variants.jsonl](data/stability_variants.jsonl) | 292 | Mở rộng ngữ cảnh, chủ ngữ và vị ngữ cho hai ngôn ngữ. |
| [stability_final.jsonl](data/stability_final.jsonl) | 16 | Bộ kiểm tra riêng, có 4 câu lỗi và 4 câu đúng ở mỗi ngôn ngữ. Các dòng mang nhãn `split=dev` để dùng với script chấm. |

## Tái tạo checkpoint

**1. Tải trọng số gốc.** Lệnh này tải tokenizer, cấu hình và trọng số PyTorch của đúng phiên bản mT5-small đã dùng vào `artifacts/base/`. Riêng tệp trọng số khoảng 1,1 GB. Hãy dành thêm dung lượng cho ba checkpoint trung gian và cuối. [Checkpoint gốc trên Hugging Face](https://huggingface.co/google/mt5-small/tree/73fb5dbe4756edadc8fbe8c769b0a109493acf7a)

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="google/mt5-small",
    revision="73fb5dbe4756edadc8fbe8c769b0a109493acf7a",
    local_dir="artifacts/base",
    allow_patterns=["*.json", "spiece.model", "pytorch_model.bin"],
)
PY
```

**2. Huấn luyện theo ba giai đoạn.** Mỗi lệnh khởi tạo từ trọng số của giai đoạn ngay trước nó. Các đường dẫn dưới `artifacts/repro/` dành cho lần tái tạo mới. Nếu thư mục checkpoint đích đã tồn tại, script sẽ yêu cầu chọn đường dẫn khác.

```bash
python train_constrained.py artifacts/base artifacts/repro/stage1 --epochs 16 \
  --extra data/stability_train.jsonl

python train_constrained.py artifacts/repro/stage1 artifacts/repro/stage2 --epochs 6 \
  --extra data/stability_train.jsonl data/stability_context.jsonl

python train_constrained.py artifacts/repro/stage2 artifacts/repro/constrained-varied --epochs 4 \
  --extra data/stability_train.jsonl data/stability_context.jsonl data/stability_variants.jsonl
```

Cả ba giai đoạn dùng AdamW, learning rate `0.00015`, batch size 6 và seed 42. Hai ma trận embedding đầu vào và đầu ra được cố định. Dropout được tắt trong lúc tính gradient. Loss chỉ tính ở vị trí có nhiều token hợp lệ để mô hình học cách chọn giữa các phương án.

Giai đoạn cuối đọc 436 bản ghi train, trong đó 432 bản ghi có vị trí cần lựa chọn. Vòng huấn luyện 4 epoch mất khoảng 4 phút 49 giây trên CPU của máy thử nghiệm. Mỗi checkpoint chứa `run.json` ghi cấu hình, thời gian, loss và SHA-256 của dữ liệu để đối chiếu giữa các lần chạy.

## Đánh giá

Dùng checkpoint vừa tái tạo để xuất cả số liệu lẫn dự đoán từng câu. Nếu dùng bản đã lưu trên máy huấn luyện, thay đường dẫn mô hình bằng `artifacts/constrained-varied`. Mỗi lần chạy cần một tên tệp kết quả mới.

```bash
python evaluate_dev.py data/stability_final.jsonl artifacts/repro/constrained-varied \
  artifacts/repro/final-results.json
```

Script chọn các dòng có `split=dev`, chuẩn hóa Unicode NFC và khoảng trắng, sau đó so khớp toàn câu, giữ phân biệt chữ hoa và dấu câu. Trong JSON đầu ra, `scores` ghi kết quả theo ngôn ngữ và `predictions` lưu câu gốc, đáp án, đầu ra thực tế cùng ID. Cột cuối dưới đây đếm riêng những câu vốn đúng mà hệ thống đã thay đổi.

| Phương pháp trên cùng 16 câu | Đúng tiếng Việt | Đúng tiếng Anh | Câu đúng bị đổi |
|---|---:|---:|---:|
| Giữ nguyên đầu vào | 4/8 | 4/8 | 0/8 |
| Checkpoint sau giai đoạn 2 | 5/8 | 4/8 | 4/8 |
| Checkpoint sau giai đoạn 3 | **8/8** | **6/8** | **1/8** |

Hai lỗi còn lại đều liên quan đến hòa hợp chủ ngữ – động từ. Mô hình giữ `cook` trong “Every Friday our host cook pasta.” và đổi nhầm `play` thành `plays` trong “Those musicians play after lunch.” Bộ 16 câu tự soạn này đo tiến bộ trên các hiện tượng đã chọn. Để kết luận về chất lượng hiệu đính tổng quát, cần thêm dữ liệu độc lập và đánh giá ở cấp chỉnh sửa.

## Kiểm tra từng bước

| Muốn kiểm tra | Lệnh hoặc mã nguồn |
|---|---|
| Định dạng, ID và trùng lặp giữa các tập trong một tệp | `python validate_data.py data/pilot.jsonl` |
| Kích thước batch, attention mask và nhãn | `python prepare_batch.py data/pilot.jsonl artifacts/base` |
| Một bước cập nhật trọng số trên hai câu train | `python train_step.py data/pilot.jsonl artifacts/base` |
| Khả năng sinh tự do khi học lại hai câu train | `python train_step.py data/pilot.jsonl artifacts/base --memorize 150 --stable-check` |
| Cách rút phép sửa và giới hạn token khi sinh | [edit_candidates.py](edit_candidates.py) và [predict.py](predict.py) |

Phép thử `--stable-check` dừng khi cả hai câu train khớp đáp án ở ba mốc liên tiếp, mỗi mốc cách nhau 10 bước. Đây là phép chẩn đoán luồng huấn luyện. Bảng đánh giá phía trên dùng 16 câu nằm ngoài tập train.

## Dữ liệu, đối chứng luật và phần việc Hiển

Quy tắc cấp phép, chuẩn hóa, gán nhãn và chia tập được ghi trong [`docs/data-labeling-and-licenses.md`](docs/data-labeling-and-licenses.md). Kiểm tra tính toàn vẹn của các tập bằng:

```powershell
python freeze_splits.py verify data/splits.lock.json
```

Đối chứng luật có báo cáo theo ngôn ngữ, split và loại lỗi tại `reports/rule-baseline-pilot.json`:

```powershell
python evaluate_rules.py data/pilot.jsonl data/stability_final.jsonl --output reports/rule-baseline-pilot.json
```
