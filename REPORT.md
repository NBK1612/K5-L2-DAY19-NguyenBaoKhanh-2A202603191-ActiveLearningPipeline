# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (YOLO26 nano, trọng số COCO), dùng cho mọi vòng. Cấu hình 50 epoch, ảnh 640, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh từ ba đoạn ghi R04, R05, R06 (10 ảnh mỗi đoạn). Tổng 80 box: `car` 72, `truck` 7, `pedestrian` 1. Có 5 ảnh không có vật đạt tiêu chí (d19_035, d19_068, d19_139, d19_231, d19_267).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Tôi dùng `python3 tools/al.py init --seed 42` và giữ nguyên danh sách. 20 ảnh rải đều trên cả 7 đoạn ghi của pool, mỗi đoạn 2–3 ảnh: R01 (d19_195, d19_247, d19_278), R02 (d19_056, d19_116, d19_137), R03 (d19_155, d19_156, d19_235), R07 (d19_007, d19_047, d19_165), R08 (d19_002, d19_028, d19_197), R09 (d19_039, d19_234, d19_249), R10 (d19_064, d19_180). Lý do giữ danh sách này:
  - **Không trùng đoạn với test.** Test lấy từ R04–R06, vòng 0 chỉ lấy từ R01–R03 và R07–R10. Model không được học trên ảnh gần giống ảnh test, nên điểm test không bị đẩy lên giả tạo.
  - **Đủ đa dạng cho model khởi đầu.** R02, R09, R10 chỉ có 6 ảnh mỗi đoạn trong pool (R01, R03, R07, R08 có 60 ảnh). Chọn ngẫu nhiên theo đoạn vẫn lấy được 2–3 ảnh từ mỗi đoạn nhỏ, nên có thêm bối cảnh: phố đông người (d19_249), hoàng hôn ngược sáng (d19_156), trời tối (d19_116), bãi đỗ xe (d19_064).
  - **Tuân thủ khoảng cách 3 giây.** Ảnh gần nhau nhất là d19_007 (R07, 36,75 s) và d19_047 (R07, 40,00 s), cách nhau 3,25 s.
  - Tổng cộng 46 box (`car` 31, `truck` 6, `pedestrian` 9). 4 ảnh không có vật đạt tiêu chí (d19_039, d19_155, d19_195, d19_278). Điểm yếu: d19_007 và d19_047 gần như cùng một khung cảnh. Seed ngẫu nhiên cũng không ưu tiên `truck`, lớp hiếm nhất.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có)
  - **Vật bị cắt ở mép ảnh.** Box dừng đúng ở mép (x = 0 hoặc x = 480). Tôi chỉ xét chiều cao ≥ 16 px, không đặt ngưỡng bề ngang. Vì vậy tôi vẫn gán khi chỉ còn một dải hẹp, miễn là còn nhận ra xe nhờ bánh xe, đèn hậu hoặc đường viền thân. Ví dụ: d19_214 (test, đuôi xe ở mép phải, box 30 × 90 px → `car`), d19_207 (vòng 2, chỉ thấy bánh trước và hông xe ở mép trái, box 19 × 80 px → `car`, giữ nguyên box model gợi ý), d19_180 (vòng 0, xe SUV đỗ bị cắt ở mép trái, box x = 1–81 → `car`).
  - **Xe tải thùng lưới nhìn thẳng từ phía sau** (cùng một xe trong d19_007, d19_047, d19_051, d19_246, đoạn R07). Chỉ thấy khung lưới và thùng, không thấy cabin. Tôi áp dụng dòng "Rơ-moóc che xe kéo" trong guideline nên không gán. Đây là quyết định còn tranh cãi; mục 3 nói thêm về ảnh hưởng của nó.
  - **Xe tải thùng bị sedan che một phần** (d19_007, d19_047, d19_246, d19_051). Gán cả hai xe, hai box được phép chồng nhau. Box `truck` chỉ ôm phần thùng nhìn thấy phía trên sedan.
  - **Ảnh không có vật đạt tiêu chí** vẫn duyệt với 0 box: d19_039, d19_155, d19_195, d19_278 (vòng 0), d19_048, d19_061 (vòng 2).
  - **Lỗi nhãn tôi phát hiện khi soát lại sau khi có kết quả.** Theo quy tắc, tôi giữ nguyên bộ test và không sửa số liệu. Mục 4 và 5 dùng các lỗi này để giải thích kết quả.
    - Test, đổi lớp giữa hai box: d19_024 (xe tải thùng gán `car`), d19_042 (người đứng gán `truck`, xe con màu đỏ gán `pedestrian`), d19_168 (đầu kéo gán `car`, SUV trắng gán `truck`), d19_253 (sedan BMW gán `truck`), d19_272 (sedan gán `truck`).
    - Test, sót vật: d19_231 (2 xe con, đang ghi là ảnh 0 box), d19_253 (3 người đứng ở góc đường), d19_266 (2 người cạnh xe mở cốp), d19_145 (1 xe đỗ bên phải).
    - Test, box trùng: d19_280 có hai box gần như trùng nhau trên cùng một xe (134–152 và 136–158).
    - Vòng 0, cùng kiểu đổi lớp: d19_249 (xe tải thùng gán `pedestrian`), d19_180 (người mặc áo phản quang ở mép phải gán `car`, xe con thứ ba gán `pedestrian`), d19_234 (xe tải thùng gán `car`, xe con trắng gán `truck`), d19_116 và d19_156 (xe con ở xa gán `pedestrian`), d19_007 (sedan gán `truck`, trong khi cùng xe đó ở d19_047 là `car`).
    - Vòng 1: d19_239 (SUV gán `pedestrian`; model gợi ý hai box chồng nhau, một `car` và một `truck`).

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model    | Ảnh train | mAP50 | Precision | Recall |    F1 | AP50 car | AP50 truck | AP50 pedestrian |
| -------- | --------: | ----: | --------: | -----: | ----: | -------: | ---------: | --------------: |
| baseline |         0 | 0.293 |     0.622 |  0.762 | 0.685 |    0.783 |      0.095 |           0.000 |
| round0   |        20 | 0.326 |     0.709 |  0.700 | 0.704 |    0.806 |      0.171 |           0.000 |
| round1   |        35 | 0.316 |     0.722 |  0.812 | 0.765 |    0.876 |      0.071 |           0.000 |
| round2   |        50 | 0.308 |     0.684 |  0.812 | 0.743 |    0.878 |      0.048 |           0.000 |

TP / FP / FN theo lớp (từ `metrics.json`, ngưỡng độ tin cậy 0,25):

| Model    | car          | truck      | pedestrian |
| -------- | ------------ | ---------- | ---------- |
| baseline | 59 / 16 / 13 | 2 / 13 / 5 | 0 / 8 / 1  |
| round0   | 55 / 12 / 17 | 1 / 3 / 6  | 0 / 8 / 1  |
| round1   | 65 / 16 / 7  | 0 / 1 / 7  | 0 / 8 / 1  |
| round2   | 65 / 17 / 7  | 0 / 2 / 7  | 0 / 11 / 1 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng   | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân                                                                                                                                            |
| ------ | ---------------------------------: | ----------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| round1 |                            15 / 15 | 39 / 14 / 3 / 8 / 7                       | d19_246 (độ bất định 0.930), d19_143 (0.903), d19_051 (0.885). Xe che nhau và nhãn vòng 0 mâu thuẫn ở cùng giao lộ R07 (d19_246, d19_051); dãy xe đỗ chồng nhau, bị cắt ở mép phải (d19_143). |
| round2 |                            15 / 15 | 30 / 2 / 0 / 8 / 3                        | d19_288 (0.802), d19_207 (0.769), d19_237 (0.728). Ngược sáng, lóa kính lái, hoàng hôn; xe chỉ còn một mảnh ở mép ảnh; xe đỗ chồng nhau ở xa.                                                 |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

Tôi mở từng ảnh trong `data/pool/images/` và so với `prelabels/roundN.xml` để tìm lý do model phân vân:

- **d19_246 và d19_051 (R07, cùng giao lộ với d19_007 và d19_047 của vòng 0).** Ngay trước xe ghi hình là một xe tải thùng lưới rất to mà tôi không gán ở vòng 0. Model thấy đặc trưng "xe" rõ nhưng bị dạy là nền, nên không có box nào chắc chắn ở đó. Bên trái, xe tải thùng bị sedan che một nửa. Hai box chồng nhau và cùng chiếc sedan này được gán `truck` ở d19_007 nhưng `car` ở d19_047. Nhãn mâu thuẫn làm độ tin cậy car/truck của các box ở đây nằm quanh 0,5. d19_051 còn có một pickup trắng bị cắt ở mép trái (box 1–70), mà pickup lại là ranh giới car/truck trong guideline.
- **d19_143 (R08).** Bốn xe đỗ dọc lề phải nhìn chéo từ bên hông, box chồng lên nhau nhiều. Xe cuối bị cắt ở mép phải (x = 459–480). Nắng gắt tạo vùng tối/sáng mạnh trên thân xe. Ở vòng 0 có rất ít ảnh dãy xe đỗ nhìn ngang, nên model chưa chắc cách tách từng xe.
- **d19_288 (R01).** Ảnh bị lóa nặng do ngược sáng và vệt bẩn trên kính lái, mặt đường gần như trắng. Bên trái là dãy xe đỗ, xe ngoài cùng chỉ còn mảnh 14 px ở mép ảnh. Độ tương phản thấp làm điểm tin cậy của mọi box tụt về giữa.
- **d19_207 (R03).** Ảnh hoàng hôn, ám màu cam. Ở mép trái chỉ còn bánh trước và hông xe (box 19 × 80 px). Hai xe đỗ ở xa bên phải nhỏ và tối. Model đặt một box ở chỗ không có xe (x ≈ 315–350, tôi xóa) và bỏ sót một xe nhỏ ở x ≈ 233–252 (tôi thêm).
- **d19_237 (R03).** Cũng là cảnh hoàng hôn ngược sáng. Hai xe đỗ bên phải chồng lên nhau và một xe bị cắt ở mép phải. Sedan ở mép trái nằm trong bóng tối.

Nhận xét về số liệu chỉnh sửa: ở vòng 1, tôi giữ nguyên 39/63 box gợi ý (62 %). Ở vòng 2, tỉ lệ này là 30/35 (86 %), chỉ chỉnh 2 box và không đổi lớp box nào. Vậy nhãn gợi ý tốt hơn rõ sau một vòng. Tuy vậy, cả hai vòng đều phải **thêm** 8 box. Model vẫn bỏ sót vật nhỏ, vật ở mép và vật bị che, nên bước ẩn box để rà lại cả ảnh vẫn cần thiết.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có)
  - mAP50 tăng từ 0,293 (baseline) lên 0,326 (round0), rồi giảm còn 0,316 (round1) và 0,308 (round2). Round2 vẫn cao hơn baseline 0,015. F1 tăng từ 0,685 lên 0,743, recall từ 0,762 lên 0,812.
  - Theo lớp: `car` 0,783 → 0,806 → 0,876 → 0,878 (+0,095); `truck` 0,095 → 0,171 → 0,071 → 0,048 (−0,047); `pedestrian` 0,000 ở mọi phase.
  - mAP50 giảm sau round0 hoàn toàn do `truck`. `car` tăng đều qua từng vòng. Với chỉ 3 lớp và 2 lớp gần như không có nhãn test (mục 5), mAP50 phản ánh kém tiến bộ thật của model.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Tốt nhất: `car`.** FN giảm 13 → 7, recall 0,819 → 0,903, FP gần như giữ nguyên (16 → 17). Phần lớn FN của baseline là pickup và SUV mà model COCO gọi là `truck` (d19_037, d19_084, d19_184, d19_220, d19_272). Sau khi học nhãn của tôi ("pickup thùng thấp → `car`"), round2 nhận đúng d19_037, d19_084, d19_184, d19_220. `car` cũng là lớp có nhiều nhãn train nhất (31 + 54 + 35 = 120 box) và nhãn nhất quán nhất.
  - **Kém nhất: `truck`** (AP50 0,048, TP = 0 từ round1) và **`pedestrian`** (AP50 = 0). Tôi thấy ba lý do:
    1. Rất ít dữ liệu train: chỉ 11 box `truck` (6 + 3 + 2) và 19 box `pedestrian` trong 50 ảnh.
    2. Nhãn test của hai lớp này phần lớn sai (mục 1). Trong 7 box `truck` test, ít nhất 4 box không phải truck (d19_042 là người, d19_168 là SUV, d19_253 và d19_272 là sedan). Box `pedestrian` duy nhất (d19_042) thực ra là xe con. Khi model dự đoán đúng thực tế thì vẫn bị tính một FP và một FN. Ví dụ, round2 dự đoán `truck` 0,52 cho đầu kéo và `car` 0,80 cho SUV ở d19_168, nhưng cả hai đều bị chấm sai. Hai FP `truck` của round2 (d19_024, d19_168) đều nằm trên xe tải thật.
    3. Nhãn train vòng 0 bị nhiễu lớp, nhất là `pedestrian` gán cho xe (d19_249, d19_180, d19_116, d19_156, sau đó thêm d19_239 ở vòng 1). Round2 vì vậy dự đoán `pedestrian` trên các vật to cỡ xe: d19_070 (0,25), d19_220 (0,40), d19_272 (0,49), d19_253 (0,68). FP `pedestrian` tăng từ 8 lên 11.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  - **Bỏ sót (FN, round2): d19_266, `car` [236, 148, 261, 178].** Xe tối màu đỗ sát lề, bị chiếc xe đang mở cốp [252, 135, 319, 186] che phần lớn đuôi. CSV của round2 không có dự đoán nào ≥ 0,25 trùng box này. Giả thuyết: vật bị che nhiều, tương phản thấp và nằm sát xe mở cốp, mà xe này cũng chỉ được dự đoán yếu (`car` 0,35). NMS hoặc độ tin cậy thấp đã loại nó. Trong 50 ảnh train có ít trường hợp "xe đỗ sát nhau, bị che quá nửa".
  - **Nhận nhầm (FP, round2): d19_253, `pedestrian` 0,68 trên box [105, 129, 141, 171].** Đây là xe tải thùng màu trắng (nhãn test `truck` [104, 128, 141, 170]). Model còn đặt thêm `car` 0,44 ở cùng vị trí, nên tính ra 2 FP và 1 FN. Giả thuyết: ở vòng 0, d19_249 có một xe tải thùng gần giống (thân trắng, hình hộp đứng) bị gán nhầm `pedestrian` [302, 93, 370, 179]. Model đã học đúng lỗi nhãn đó. Đây là lỗi do tôi, không phải do model.
  - **Lưu ý khi đọc FP.** Khoảng 8/17 FP `car` của round2 là xe có thật nhưng thiếu nhãn hoặc nhãn sai lớp trong test: d19_231 (2 xe, 0,81 và 0,70), d19_145 (0,75), d19_266 (0,64), d19_042, d19_168, d19_253, d19_272. Tương tự, 5/11 FP `pedestrian` là người thật bị sót nhãn (3 người ở d19_253, 2 người ở d19_266). Vì vậy precision thật của model cao hơn số trong bảng.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - **Nhiều vật hơn.** Vòng 0 có trung bình 2,3 box/ảnh (46/20) và 4 ảnh rỗng. Vòng 1 có 4,3 box/ảnh (64/15) và không có ảnh rỗng. Vòng 2 có 2,7 box/ảnh (40/15) và 2 ảnh rỗng (d19_048, d19_061: ảnh model không có box nào nên nhận điểm 0,5).
  - **Nhiều xe bị cắt ở mép và xe đỗ chồng nhau.** 9/15 ảnh vòng 1 và 6/15 ảnh vòng 2 có box chạm mép ảnh, so với 2/20 ảnh ở vòng 0. Model chọn đúng những gì nó yếu: dãy xe đỗ ngược sáng (d19_143, d19_129), vật ngoài lớp dễ nhầm (d19_093: model gợi ý `pedestrian` cho xe buýt, tôi đã xóa), ngược sáng và hoàng hôn (d19_288, d19_207, d19_237).
  - **Kém đa dạng về đoạn ghi.** Vòng 1 tập trung vào R07 (6 ảnh) và R08 (4), không có ảnh nào từ R01, R02. Vòng 2 tập trung vào R01 (5) và R03 (4). Vòng 0 thì phủ đều 7 đoạn. Model còn quay lại đúng giao lộ R07 có nhãn mâu thuẫn ở vòng 0 (d19_246, d19_051), nên chiến lược bất định đã giúp lộ ra lỗi nhãn của tôi.
  - **Lệch về `car`.** Ảnh model chọn hầu như chỉ có `car` (vòng 1: 54/64 box, vòng 2: 35/40 box). Độ bất định tính trên tối đa 3 box bất định nhất, mà xe con lại chiếm đa số, nên lớp hiếm như `truck` không được ưu tiên. Điều này khớp với việc `car` tăng đều còn `truck` không cải thiện.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - **Quá ít mẫu cho hai lớp hiếm.** Test có 72 box `car`, nhưng chỉ 7 box `truck` và 1 box `pedestrian`. AP50 `pedestrian` do đúng một box quyết định, nên chỉ có thể là 0 hoặc gần 1. Một box `truck` đúng hay sai làm AP50 `truck` dao động hàng chục điểm phần trăm. Vì mAP50 là trung bình của 3 lớp, mức chênh 0,308 / 0,316 / 0,326 giữa các vòng nằm trong vùng nhiễu. Tôi không kết luận "vòng sau kém hơn" từ con số này.
  - **Ảnh tương quan và ít bối cảnh.** 30 ảnh đến từ 3 đoạn ghi (R04–R06), mỗi đoạn 10 ảnh cùng tuyến đường, cùng thời tiết và ánh sáng ban ngày. Bộ test không có cảnh hoàng hôn, ban đêm hay phố đông người, trong khi model chọn nhiều ảnh như vậy ở pool. Kết quả chỉ nói về các đoạn đường giống R04–R06, chưa đủ để nói model tổng quát.
  - **Nhãn test có lỗi, phát hiện sau khi đã chốt.** Có 5 ảnh đổi lớp, 4 ảnh sót vật và 1 box trùng (mục 1). Theo quy tắc, tôi không sửa test. Vì vậy số liệu `truck` và `pedestrian` đo độ lệch giữa model và nhãn sai nhiều hơn là chất lượng model, và nhiều FP thực ra là dự đoán đúng (mục 4). Chỉ AP50 `car` (0,783 → 0,878) là đủ tin cậy để so các vòng. Bài học: cần soát riêng lớp của từng box trước khi chốt test, không chỉ soát vị trí box.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - **Dừng ở vòng 2** (50 ảnh train, `models/final.pt` là model round2). Vòng 3 không bắt buộc, nhưng danh sách 15 ảnh và nhãn gợi ý đã có trong `selections/round3.txt` và `prelabels/round3.xml`. Tôi dừng vì ba lý do:
    1. Hết thời gian của buổi lab (240 phút).
    2. Lợi ích đã bão hòa: AP50 `car` chỉ tăng 0,876 → 0,878 từ round1 sang round2, và 86 % box gợi ý vòng 2 được giữ nguyên.
    3. Nút thắt hiện tại là chất lượng nhãn (đổi lớp ở vòng 0 và trong test), không phải số lượng ảnh. Thêm 15 ảnh toàn `car` sẽ không sửa được `truck` và `pedestrian`.
  - **Nếu có thêm hai giờ**, theo thứ tự ưu tiên:
    1. **Sửa nhãn train** (khoảng 30 phút). Soát lại lớp từng box của vòng 0 và vòng 1 (d19_007, d19_116, d19_156, d19_180, d19_234, d19_239, d19_249) và thống nhất cách xử lý xe tải thùng lưới ở R07. Sau đó train lại từ round0 với cùng weight và cấu hình như README hướng dẫn. Đây là thay đổi tôi tin sẽ giảm FP `pedestrian` trên xe nhiều nhất.
    2. **Làm vòng 3** với 15 ảnh model đã chọn (khoảng 35 phút), để kiểm tra AP50 `car` còn tăng hay đã bão hòa thật.
    3. **Chọn ảnh có cân bằng lớp** (khoảng 30 phút). Thêm vào vòng sau vài ảnh pool có dự đoán `truck`/`pedestrian`, hoặc kết hợp độ bất định với điều kiện phủ nhiều đoạn ghi. Lý do: chiến lược hiện tại gần như chỉ chọn ảnh nhiều `car`.
    4. **Thêm một bộ đánh giá phụ** (khoảng 25 phút). Gán nhãn độc lập thêm ảnh từ R04–R06 và cách tính khoảng tin cậy bootstrap theo ảnh cho mAP50, để biết chênh lệch giữa các vòng có ý nghĩa hay không. Bộ test chính thức và số liệu trong `results/` giữ nguyên; kết quả phụ ghi riêng trong báo cáo.
