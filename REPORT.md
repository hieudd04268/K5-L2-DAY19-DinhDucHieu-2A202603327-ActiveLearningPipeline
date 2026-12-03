# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** yolo26n.pt (YOLO26 nano, trọng số COCO). Cấu hình giữ nguyên mọi vòng: 50 epoch, imgsz 640, freeze=23, seed 19. Train trên máy local (torch 2.14.1+cu126, ultralytics 8.4.215).
- **Số ảnh test và số box theo từng lớp** 30 ảnh (R04, R05, R06): car 82, truck 10, pedestrian 11. Bốn ảnh không có vật cần gán: d19_035, d19_068, d19_139, d19_267.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `al.py init --seed 42`, chọn xoay vòng qua các đoạn ghi trong pool, hai ảnh cùng đoạn cách nhau ≥ 3 giây. Cách này trải ảnh ra nhiều đoạn ghi và tránh các khung gần như trùng nhau, để 20 ảnh đầu tiên phủ được nhiều cảnh nhất. Tôi giữ nguyên danh sách do `init` chọn, không đổi ảnh nào: 20 ảnh đã trải đều qua các đoạn ghi và có đủ cả ba lớp, nên không cần chọn tay thêm. Vòng 0 có car 32, truck 7, pedestrian 5 box.
- **Quy ước tôi tự thêm khi gán nhãn**
  - Xe nhà di động (RV/motorhome) → `truck`, vì đây là xe cỡ lớn chuyên dụng và guideline chưa có mục riêng (d19_272, hai xe).
  - Pickup lắp thùng dụng cụ cao hơn cabin → `truck`, như xe tiện ích ở d19_070 và d19_272. Pickup thùng thấp chuẩn, kể cả có giá nóc hoặc đang kéo rơ-moóc → `car` (d19_037, d19_084, d19_184, d19_220).
  - Van trắng nhìn từ phía trước, không thấy kính bên thân → `truck` (van chở hàng, d19_024). Xe trắng bị che, không rõ có phải thân kín không → `car` (d19_084).
  - Người đứng sau xe, chỉ nhìn thấy qua cửa kính → vẫn gán `pedestrian`, box ôm phần thấy (d19_084). Người ngồi ghế lái → không gán (d19_037).
  - Box gộp hai xe ở xa → tách ra, chỉ giữ xe đạt ngưỡng 16 px (d19_042).
  - Xe sát ngưỡng cao 16 px (khoảng 15,6–15,9 px khi kéo sát mép) → không gán (d19_145, d19_266).

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.715 | 0.816 | 0.777 | 0.796 | 0.879 | 0.399 | 0.866 |
| round0 | 20 | 0.747 | 0.851 | 0.718 | 0.779 | 0.901 | 0.579 | 0.760 |
| round1 | 35 | 0.731 | 0.802 | 0.825 | 0.813 | 0.894 | 0.485 | 0.815 |
| round2 | 50 | 0.761 | 0.814 | 0.806 | 0.810 | 0.898 | 0.543 | 0.843 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

Model round2 có mAP50 cao nhất (0.761, tăng 0.046 so với baseline). Kết quả không tăng đều qua các vòng: round1 thấp hơn round0 (0.731 so với 0.747), chủ yếu do AP50 truck giảm từ 0.579 xuống 0.485. Đổi lại, recall của round1 tăng mạnh (0.718 → 0.825).

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 60 / 4 / 1 / 4 / 5 (70 box gợi ý → 69 box sau duyệt; giữ nguyên 86 %) | 15 ảnh do model round0 chọn: d19_012, d19_051, d19_075, d19_089, d19_097, d19_121, d19_129, d19_133, d19_177, d19_188, d19_207, d19_228, d19_238, d19_271, d19_286. Theo `results/round0/scores.csv`: d19_089 (uncertainty 0.922, 6 box ở conf ≥ 0,05) là ảnh ngược sáng, mặt đường cháy sáng; dãy xe đỗ bên trái chồng lên nhau, và phía sau có một xe trắng thân cao khó nói là car hay truck. d19_097 (0.879, 7 box) chụp lúc hoàng hôn ngược sáng; có pickup trắng đỗ bên trái (dễ lẫn car/truck), xe đỗ sát nhau và một xe bị cắt ở mép phải. d19_238 (0.879, 9 box) có người đi bộ đứng sát cột đèn, bị che một phần; bãi xe xa bên phải có pickup, xe thùng phẳng và xe con chồng lên nhau, đều nhỏ và khó tách. Chung lại, model phân vân vì ánh sáng khó, vật chồng lấn và lẫn car/truck. |
| round2 | 15 / 15 | 39 / 2 / 2 / 1 / 5 (48 box gợi ý → 44 box sau duyệt; giữ nguyên 81 %) | Theo `scores.csv` của model round1: d19_107 (uncertainty 0.803, 6 box ở conf ≥ 0,05) và d19_167 (0.791, 5 box) là hai ảnh bất định nhất trong số được chọn. d19_172 (0.726) có tới 8 box ứng viên. Model có nhiều box ở mức tin cậy trung bình: vật nhỏ, ở xa hoặc bị che, khó quyết định có hay không, là car hay truck. d19_057 và d19_061 không có box nào ở conf ≥ 0,05 nên nhận uncertainty mặc định 0.5. Ảnh rỗng kiểu này kiểm xem model có bỏ sót hẳn vật nào không. |

Ở round1, box thừa và box sót gần ngang nhau (xóa 5, thêm 4): model round0 vừa nhận nhầm vừa bỏ sót. Đến round2, lỗi chủ yếu là box thừa (xóa 5, chỉ thêm 1), tức model round1 đã ít bỏ sót hơn. Đổi lớp chỉ 1–2 box mỗi vòng, đều thuộc nhầm lẫn car/truck.

Model round2 đã chọn 15 ảnh cho round3 (`selections/round3.txt`, ví dụ d19_202 với uncertainty 0.626, d19_071 với 0.543), nhưng vòng này chưa được gán và train (xem mục 5).

## 4. Phân tích

- **So sánh model sau train với baseline COCO.** Sau 50 ảnh train (round2), mAP50 tăng từ 0.715 lên 0.761. Recall tăng 0.777 → 0.806, precision gần như giữ nguyên (0.816 → 0.814). Theo lớp: car 0.879 → 0.898 (+0.019), truck 0.399 → 0.543 (+0.144), pedestrian 0.866 → 0.843 (−0.023).
- **Lớp cải thiện nhiều nhất và lớp kém nhất.** Truck tăng nhiều nhất nhưng vẫn là lớp kém nhất. Baseline COCO coi pickup là truck, còn guideline xếp pickup thùng chuẩn vào `car`. Fine-tune giúp model học một phần quy ước này, nhưng chưa đủ: model round2 vẫn đoán `truck` cho pickup ở d19_037, d19_084, d19_184 (IoU với box nhãn ≥ 0,89 nhưng sai lớp), nên mỗi xe tính thành một FP và một FN. Bộ test chỉ có 10 box truck, nên một lỗi đã làm AP50 truck dao động mạnh giữa các vòng (0.579 → 0.485 → 0.543). Pedestrian giảm nhẹ so với baseline. Vòng 0 chỉ có 5 box người, và với freeze=23 chỉ phần head được train trên dữ liệu chủ yếu là xe. Pedestrian tụt mạnh ở round0 (0.760) rồi hồi dần khi có thêm ảnh có người (0.815 → 0.843).
- **Lỗi theo ID ảnh** (model round2, `test_predictions.csv`, conf ≥ 0,25, khớp IoU ≥ 0,5):
  - *Bỏ sót:* **d19_115**, chiếc xe trắng phía trước bị xe gần che gần hết (box nhãn 202,128 – 258,162). Model chỉ phát hiện xe gần (IoU với vật bị sót chỉ 0,09). Giả thuyết: phần nhìn thấy có hình chữ L (nóc xe và một bên thân), không giống hình xe nguyên vẹn mà model đã học, và trong 50 ảnh train có ít xe bị che kiểu này. Tương tự ở **d19_170**: hai xe đỗ sau bụi cây bị sót.
  - *Nhận nhầm:* **d19_267**, `truck` 0.71 ở (384,151 – 452,212). Đây là cụm thùng rác có bánh xe màu tối bên lề đường; ảnh này không có vật nào cần gán. Giả thuyết: khối hộp tối có bánh và nhãn trắng giống đuôi xe tải nhìn từ sau, trong bóng râm, và tập train không có hard negative loại này. Một lỗi nhận nhầm khác là **d19_253**: người đang đạp xe bị đoán `pedestrian` 0.53, trong khi guideline bỏ người đang đạp xe.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Vòng 0 chọn theo độ phủ: xoay vòng qua các đoạn ghi, giãn cách thời gian, không dựa vào model. Ở round2 và round3, ảnh được chọn dựa trên độ bất định của model: những ảnh có nhiều box ở mức tin cậy trung bình (vật nhỏ, xa, bị che, xe dễ lẫn car/truck), cộng thêm vài ảnh model không phát hiện gì (d19_057, d19_061, d19_080, d19_110). Danh sách chọn không trùng với top uncertainty, vì `al.py` lọc thêm ba luật: hai ảnh cùng đoạn ghi phải cách nhau ít nhất 3 giây, loại ảnh gần như trùng hình, và mỗi vòng lấy tối đa 2 ảnh không có box nào. Ví dụ d19_229 (0.942 khi chọn cho round2, 0.963 khi chọn cho round3) đứng đầu cả hai lần nhưng bị loại cả hai lần. Ảnh này thuộc đoạn R07 ở giây 52,25, chỉ cách 1,5 giây so với d19_051 (R07, giây 50,75) đã được chọn ở round1, dưới mức 3 giây. Pre-label trên ảnh do model chọn cần sửa ít: 81–86 % box giữ nguyên.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- **Bộ test nhỏ.** 30 ảnh đến từ chỉ ba đoạn ghi (R04–R06), nên các khung trong cùng đoạn tương quan với nhau và chỉ phủ vài kiểu đường, ánh sáng, thời tiết. Truck chỉ có 10 box và pedestrian 11 box, nên một box đúng hay sai đủ làm AP50 của lớp đó đổi vài điểm phần trăm. Vì vậy chênh lệch giữa các vòng (0.731 / 0.747 / 0.761) phần lớn nằm trong mức nhiễu của một lần train với một seed. Tôi chỉ kết luận được xu hướng chung (fine-tune giúp truck, mAP50 tăng so với baseline), không kết luận được vòng nào tốt hơn vòng nào một cách chắc chắn.
- **Dừng ở round2.** Round2 cho mAP50 cao nhất (0.761), nhưng mức tăng so với round0 chỉ 0.014 và vẫn nằm trong mức nhiễu nêu trên. Lỗi còn lại chủ yếu do quy ước lớp (pickup/truck) và hard negative, nên thêm ảnh bất định chưa chắc sửa được. Round3 đã được chọn (15 ảnh) nhưng chưa gán và train. Nếu có thêm hai giờ, tôi sẽ: (1) gán và train round3; (2) rà lại nhãn train cho nhất quán giữa pickup và truck, rồi thêm có chủ đích ảnh pickup và xe bị che một phần; (3) thêm hard negative như thùng rác, người đạp xe; (4) train lại với 2–3 seed và thử freeze ít layer hơn, để biết chênh lệch giữa các vòng là thật hay chỉ là nhiễu.