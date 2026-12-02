# Báo cáo Day 18

Mã số: 2A202603039

Link fork GitHub: https://github.com/tuyenda2011/K5-L2L3-Lab-Day18-2A202603039-DangAnhTuyen-DomainGap-Augmentation

Nơi train: Google Colab, GPU CUDA

Hỗ trợ từ AI: AI hỗ trợ đọc hiểu yêu cầu đề bài và chau chuốt lời văn báo cáo.

## 1. Dữ liệu và rà nhãn

Dữ liệu gồm 30 ảnh thật để train, 24 ảnh thật để so cấu hình, 448 ảnh mô phỏng để lựa chọn và 24 ảnh mô phỏng để đo domain gap. Hai lớp cần nhận diện là `car` và `person`; người đang đi xe đạp hoặc xe máy được loại theo quy tắc bài.

Kết quả rà nhãn từ lệnh `labels`:

| Tập | Giữ nguyên | Chỉnh | Thêm | Xóa | Car | Person |
|---|---:|---:|---:|---:|---:|---:|
| Test thật | 121 | 1 | 1 | 21 | 103 | 20 |
| Train thật | 144 | 1 | 8 | 32 | 140 | 13 |

Các lỗi chính là box thừa trên nắp capo trong `r045.jpg`, `r047.jpg`, thiếu người và box chỉ bao phần chân trong `r058.jpg`, hoặc gán người đi xe đạp thành `person` trong `r018.jpg`. Trường hợp khó là `r062.jpg`: xe bị hàng cây che gần hết nên chỉ đánh dấu phần còn nhìn thấy. Một số vật nhỏ, tối hoặc bị che vẫn có thể còn sai nhãn.

Nhãn được lưu trong hai XML và xuất sang YOLO. Ảnh đối chiếu: [test_labels.jpg](results/test_labels.jpg), [train_labels.jpg](results/train_labels.jpg). Số chỉnh/thêm/xóa theo cách ghép box của công cụ; sửa box quá nhiều có thể được tính thành xóa và thêm.

## 2. Baseline và domain gap

Hai baseline cùng dùng YOLO26n, seed 0, 400 bước, `imgsz=480`, `freeze=10` và không augmentation. `real_only` dùng 30 ảnh thật; `synth_only` dùng 448 ảnh mô phỏng. Số liệu lấy từ các JSON trong `results/` và lệnh `compare`, theo thang AP50 từ 0 đến 100.

Domain gap (điểm AP50): 58.0

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 42.0 | 61.5 | 22.4 | 88.0 |
| synth_only | 42.0 | 52.4 | 31.6 | 100.0 |

Domain gap của `synth_only` là 100.0 − 42.0 = 58.0 điểm. Dù hai baseline có cùng AP50 thật sau làm tròn, recall của `synth_only` chỉ đạt 37.4%, thấp hơn 51.2% của `real_only`. Model train bằng synthetic vẫn bỏ sót nhiều vật thể trên ảnh thật.

Trong [synth_only_misses.jpg](results/synth_only_misses.jpg), `r028.jpg` bị bỏ sót người đi bộ giữa đường và nhiều xe nhỏ phía xa, nhưng tìm được xe lớn gần camera. Ảnh thật có bóng cây, ngược sáng và che khuất; các cảnh synthetic trong batch có bề mặt dựng hình và bố cục lặp lại. Đây là khác biệt có thể góp phần gây gap, chưa phải bằng chứng tách riêng được từng nguyên nhân.

## 3. Quá trình thử nghiệm

Bốn lượt thử giữ nguyên 30 ảnh thật, seed và các thông số train của baseline. Synthetic được công cụ chọn cố định theo seed từ bộ đề; chưa lọc theo thời tiết hoặc loại ảnh thủ công. Nhóm 100 ảnh là một phần của nhóm 200 ảnh. Danh sách từng lượt nằm trong `datasets/<tên>/train.txt`.

- **`thu1` — thêm 200 ảnh synthetic:** Giả thuyết là dữ liệu bổ sung giúp nhận diện tốt hơn khi chỉ có 30 ảnh thật. AP50 đạt 59.3, tăng 17.3 điểm so với `real_only`. Lượt sau giảm số synthetic để kiểm tra ảnh hưởng của lượng dữ liệu.
- **`thu2` — giảm còn 100 ảnh synthetic:** Thử xem bớt dữ liệu mô phỏng có giảm ảnh hưởng khác miền hay không. AP50 giảm xuống 51.7, thấp hơn `thu1` 7.6 điểm. Vì vậy, giữ nhóm 100 ảnh và thử cải thiện bằng augmentation. Dòng `note` còn ghi 200 do sao chép; cấu hình và dữ liệu thực tế đã chạy là 100 ảnh.
- **`thu3` — thêm lật ngang `fliplr=0.5`:** Mục đích là tăng đa dạng hướng xuất hiện của vật thể. AP50 tăng lên 55.9, hơn `thu2` 4.2 điểm; AP50 `person` tăng từ 35.6 lên 43.0. Lượt tiếp theo giữ lật ngang và thêm mosaic để thử thay đổi bố cục.
- **`thu4` — thêm `mosaic=0.5`:** Giả thuyết là ghép cảnh giúp model học trong nhiều ngữ cảnh hơn. AP50 vẫn đạt 55.9 sau làm tròn, dù recall tăng từ 62.6% lên 65.0%. Vì chưa cải thiện AP50 và vẫn thấp hơn `thu1`, cấu hình này không được chọn.

Ở [thu3_batch.jpg](results/thu3_batch.jpg), xe/người vẫn nhận ra sau biến đổi và các box được xem còn bám vật thể. [thu4_batch.jpg](results/thu4_batch.jpg) cho thấy các cảnh ghép có đường nối và vật thể bị cắt ở biên; một số box nhỏ khó kiểm tra trên ảnh tổng hợp. Mosaic tạo thêm biến thể nhưng chưa mang lại AP50 cao hơn trong lượt chạy này.

Các lượt chỉ dùng augmentation lúc train, không tạo bản sao offline và không sửa `scripts/augment.py`. Việc giảm synthetic cũng thay đổi thành phần và tần suất lấy mẫu, nên chưa thể quy toàn bộ chênh lệch giữa `thu1` và `thu2` cho riêng số lượng ảnh.

## 4. Kết quả và kết luận

Bảng từ lệnh `compare` dưới đây tổng hợp cả sáu lượt. `car` và `person` là AP50 trên ảnh thật; recall và precision dùng ngưỡng tin cậy 0.25. Cột Aug chỉ đếm ảnh tạo thêm offline, nên bằng 0 cả ở các lượt có augmentation lúc train.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 42.0 | 61.5 | 22.4 | 51.2 | 66.3 | 88.0 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 42.0 | 52.4 | 31.6 | 37.4 | 83.6 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 59.3 | 70.5 | 48.1 | 60.2 | 77.1 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 55.9 | 68.8 | 43.0 | 62.6 | 71.3 | 100.0 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 55.9 | 68.5 | 43.2 | 65.0 | 72.1 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 51.7 | 67.7 | 35.6 | 59.3 | 65.2 | 99.7 |

Cấu hình được chọn là **`thu1`** trong [experiments/thu1.json](experiments/thu1.json): 30 ảnh thật và 200 ảnh synthetic, không augmentation. AP50 thật đạt **59.3**, tăng **17.3 điểm** so với `real_only`; riêng `car` tăng 9.0 điểm và `person` tăng 25.7 điểm. Trộn dữ liệu mang lại kết quả tốt nhất trong các cấu hình đã thử, còn augmentation chưa vượt được mốc này.

Model vẫn bỏ sót vật thể nhỏ hoặc bị che trong `r028.jpg`, `r032.jpg`, và người trong bóng tối ở `r015.jpg`; có thể xem tại [thu1_misses.jpg](results/thu1_misses.jpg). Kết quả hiện tại còn giới hạn: chỉ chạy một seed, nhãn có trường hợp khó và cả sáu cấu hình đều được chọn trên cùng 24 ảnh thật. Vì vậy, mức tăng 17.3 điểm chưa bảo đảm lặp lại trên tập chấm riêng của Coach. Hướng tiếp theo là lọc synthetic gần cảnh thật hơn, kiểm tra nhãn còn mơ hồ và đánh giá nhiều seed trên tập độc lập.
