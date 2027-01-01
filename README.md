# semilinear-lab

Census kiểm chứng headline của **Decoupling Time and State: Non-Autonomous
Semi-Linear Caching for Diffusion and Flow Transformers**
(arXiv:2612.50343, Chen/Wang/Zeng/Zhou/Burnaev/Sun/Duan/Gao, nộp
31/12/2026). Abstract nêu: SemiLinearCache là predictor zero-calibration,
zero-probe theo từng batch row; cộng **1,25 ms mỗi skip** và **zero extra
peak allocated VRAM** trên FLUX.1-dev; một predictor đóng băng dùng cho năm
backbone **dẫn đầu mọi metric trên SD3.5-Large (tới 1,49× iso-quality
speedup)**, **thắng 18/18 so sánh BD-Latency** trên FLUX.1-dev và
Wan2.1-1.3B, độ trung thực cấu trúc mạnh trên DiT-XL/2 và SANA-600M; đồng
thời thừa nhận open-loop extrapolation và giảm bước trực tiếp vẫn cạnh
tranh được trên model mượt hơn hoặc nhẹ hơn.

Repo này không chạy hệ gốc. Nó tính chính xác bằng `Fraction` (thư viện
chuẩn thuần) những gì headline khóa được và các kịch bản cực đoan vẫn tương
thích với nó, vì abstract không nêu tên metric/baseline, số prompt/seed,
latency/chất lượng/VRAM tuyệt đối, dung sai iso-quality, biên thắng
BD-Latency, cách chia 18 so sánh giữa hai model, số skip, phần cứng, độ
phân giải, số bước, batch size hay khoảng tin cậy.

## Phát hiện chính

- **1,49× là trần ("up to"), không phải trung bình**: thời gian còn
  **67,11%**, tiết kiệm **32,89%** — trên generation 10 s tiết kiệm 3,289 s,
  trên 1 s chỉ 0,329 s. Nếu 1,49× là max của lưới 9 ô và các ô còn lại ở
  0,9× (chậm hơn baseline), trung bình lưới chỉ **0,966×** mà headline vẫn
  đúng nguyên văn. Số ô của lưới trống.
- **Sàn Amdahl**: ngay cả overhead bằng 0, đạt 1,49× đòi hỏi bỏ qua ít
  nhất **32,89%** compute của baseline; overhead thật đẩy tỉ lệ skip cần
  thiết cao hơn nữa. Tỉ lệ skip thực tế trống.
- **1,25 ms/skip ăn bao nhiêu tùy độ nặng của step**: step 5 ms thì
  overhead ăn **25%** phần tiết kiệm gộp, step 10 ms ăn 12,5%, step 100 ms
  chỉ 1,25% — khớp với lời thừa nhận phương pháp yếu thế trên model nhẹ,
  nhưng thời gian step tuyệt đối trống nên không biết đang ở chế độ nào.
  20 skip = 25 ms, bằng 5% của generation 0,5 s nhưng chỉ 0,25% của 10 s.
- **Batch size trống**: predictor chạy theo từng batch row; nếu 1,25 ms là
  mỗi row và scale tuyến tính, batch 8 với 20 skip là **200 ms** chứ không
  phải 25 ms. Abstract không nói batch lúc đo.
- **18/18 BD-Latency**: sign test độc lập p = 1/262144 ≈ 3,8e-6, Wilson
  95% cho tỉ lệ thắng [82,4%; 100%], fragility 6 lần lật mới qua p = 0,05.
  Nhưng 18 so sánh dùng chung model/prompt/phương pháp nên không độc lập,
  và cách chia giữa hai model trống: chia 9+9 cho mỗi model p = 1/512,
  chia 17+1 thì một model chỉ có bằng chứng 1/1 (p = 1/2).
- **Biên thắng BD-Latency hoàn toàn trống**: thắng 18/18 cách nhau 0,01%
  mỗi ô và thắng cách 30% mỗi ô đều khớp cùng headline; "dẫn đầu mọi
  metric" cũng không có số metric m (sign p = 1/2^m) lẫn tên metric.
- **Phủ sóng 3/5 backbone có tuyên bố thắng rõ** (SD3.5-Large dẫn đầu,
  FLUX.1-dev + Wan2.1-1.3B thắng BD-Latency); 2/5 còn lại (DiT-XL/2,
  SANA-600M) chỉ là "strong structural fidelity" định tính, không con số.
- **"Zero extra peak VRAM"** là peak allocated, không phải reserved, và
  VRAM tuyệt đối trống: trạng thái predictor nhỏ nhưng khác 0 vẫn có thể
  nằm dưới khoảng trống của peak do thành phần khác quyết định. "Exact
  BF16 constant-anchor reproduction" chỉ là trường hợp hằng số, không nói
  gì về độ lớn lỗi ngoài trường hợp đó; hằng số đóng băng (λ, ngưỡng gate
  cos²θ) cũng không có giá trị trong abstract dù tuyên bố zero-calibration.

## Chạy

```bash
python3 -m unittest -v   # 15 test
python3 benchmark.py     # bảng census
```

## English summary

Exact-arithmetic census of the SemiLinearCache headline (arXiv:2612.50343):
up to 1.49x iso-quality speedup on SD3.5-Large, 18/18 BD-Latency wins on
FLUX.1-dev and Wan2.1-1.3B, +1.25 ms per skip, zero extra peak VRAM. The
abstract omits metric/baseline names, prompt/seed counts, absolute
latency/quality/VRAM, the iso-quality tolerance, BD-Latency margins, the
split of the 18 comparisons, skip counts, hardware and CIs. Key findings:
1.49x is a maximum whose grid mean can sit below 1x; Amdahl requires
skipping at least 32.89% of baseline compute; 1.25 ms overhead eats 25% of
a 5 ms step but 1.25% of a 100 ms step; 18/18 gives sign p=3.8e-6 only
under independence, and a 17+1 split would leave one model with 1/1
evidence; explicit win claims cover 3 of 5 backbones.
