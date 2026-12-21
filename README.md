# quotaaccept-lab

Mô phỏng chính xác quy mô nhỏ **QuotaAccept** — kiểm chứng tuần tự
tối ưu cho speculative decoding nhiều candidate — theo Zhi-Kai Chen,
Mo-Han Ding, Wen-Hao Guo, De-Chuan Zhan và Han-Jia Ye,
*QuotaAccept: Exact and Optimal Sequential Verification for
Multi-Candidate Speculative Decoding*
([arXiv:2612.31275](https://arxiv.org/abs/2612.31275), nộp
18/12/2026). Đã đọc abstract + toàn văn HTML: mô hình `b` candidate
iid từ draft `q`, verifier tuần tự quyết định từng candidate trước
khi xem candidate tiếp theo, ràng buộc exact (token phát ra có luật
đúng phân phối đích `p`), quota `p(y)` dùng chung, ngưỡng
`D_1 > … > D_b > D_{b+1} = 0` từ phương trình một chiều
`Γ(x) = D_1(x) − D_2(x) − 1 = 0` với
`D_j(x) = φ⁻¹(x + D_{j+1}(x))`, `φ(D) = Σ_y [Dq(y) − p(y)]₊`;
xác suất chấp nhận `a_j(y) = min(1, [r(y) − D_{j+1}]₊/(D_j − D_{j+1}))`,
`r(y) = p(y)/q(y)`; fallback tỉ lệ `[p(y) − D_1q(y)]₊`; Định lý 3
(exactness, `β_QA = Ψ(D_1) = Σ_y min(p(y), D_1q(y))`), Định lý 4
(tối ưu trong mọi exact sequential verifier, kể cả phụ thuộc lịch
sử), SpecInfer = recursive rejection sampling (RRS), optimum joint
`1 + min_H [p(H) − q(H)^b]`, biến thể xấp xỉ giữ exactness.

Lab này cài lại độc lập bằng thư viện chuẩn thuần, **số học hữu tỉ
chính xác toàn bộ**: `φ⁻¹` và đệ quy ngưỡng là hàm tuyến tính từng
đoạn (PL) với điểm gãy hữu tỉ, hợp PL chính xác cho `Γ` và nghiệm
hữu tỉ `x_QA` không sai số bisection; oracle LP trên **mọi**
verifier phụ thuộc lịch sử (biến dòng `f[h]`, `g[h,y]`, simplex hai
pha quy tắc Bland trên `Fraction`) chứng nhận độc lập tính tối ưu;
RRS, equal-quota split, joint optimum dạng đóng, liệt kê mọi bộ
candidate kiểm exactness. Float chỉ ở bảng nhiệt độ minh họa và
được ghi rõ.

## Phát hiện chính (số chính xác, quy mô nhỏ)

- **Định lý 4 kiểm chứng tuyệt đối bằng oracle LP lịch sử**: optimum
  LP trên mọi verifier phụ thuộc lịch sử bằng đúng `β_QA` trong
  45/45 ca (V=3 b=2,3; V=4 b=2,3) — history-free của QuotaAccept
  không mất gì, đúng như bài báo chứng minh. Exactness: 180/180
  verifier (QA/RRS/equal-split) cho luật đầu ra bằng đúng `p` khi
  liệt kê mọi bộ candidate; đẳng thức suffix (4)
  `Σ_{i≥j} m_i(y) = min(p(y), D_jq(y))` đúng 400/400 suffix.
- **Ví dụ chuẩn** `p=(1/2,1/3,1/6)`, `q=(1/6,1/3,1/2)`:
  `β_QA = 2/3, 19/24, 43/48, 283/288, 1` tại `b=1..5` — chạm 1
  (fallback biến mất) ngay ở `b=5`, trong khi RRS mới 0,839 và
  equal-split còn *giảm* theo `b` (0,667 → 0,656 tại `b=8`): chia
  đều quota là chiến lược tệ dần khi thêm candidate. Dự trữ quota
  rất cực đoan: ở `b=4` hai lần kiểm tra đầu chỉ chấp nhận token
  `r=3` (`a_1 = a_2 = (1,0,0)`), token `r=1/3` chỉ được xét ở lần
  cuối với xác suất `48/53`.
- **Mức tăng so với RRS/SpecInfer ở quy mô nhỏ cùng cỡ bài báo báo
  cáo** (bài: accept length +6,2–13,8% trên SpecBench): ngẫu nhiên
  200 ca/ô, tăng tương đối `β_QA/β_RRS − 1` trung bình
  8,6–11,2% (V=3..8, b=2..8), tối đa 27,7% (V=5, b=8); lưới đối
  kháng V=3 bước 1/10 cho khe tuyệt đối lớn nhất
  `311/1750 ≈ 0,178` tại `p=(1/5,3/10,1/2)`, `q=(3/10,1/2,1/5)`,
  `b=3` (`β_QA=69/70` so RRS `101/125`).
- **Khe joint − sequential là thật nhưng nhỏ**: trung bình
  0,003–0,013, nghiêm ngặt trong 57–162/200 ca tùy ô, tối đa lưới
  đối kháng `3/50 = 0,06` tại `p=(0,2/5,3/5)`, `q=(1/5,1/5,3/5)`,
  `b=2`. Bài báo đo trên mô hình thật khe 0,29–1,11 điểm phần trăm
  — cùng bậc độ lớn.
- **`β` chạm 1 ở `b` hữu hạn luôn luôn** (khi `q` phủ support của
  `p`): V=4 ngẫu nhiên 100 ca, `b` nhỏ nhất để `x_QA=0` phân bố
  2..20 (trung vị 4–5), không ca nào chưa chạm ở `b=20`. Ngược lại
  token `q(y)=0 < p(y)` đặt trần cứng `β ≤ 1 − Σ_{q=0} p` mọi `b`
  (kiểm chứng `3/4` tại b=1..16) — thêm candidate không cứu được
  support thiếu.
- **Biến thể xấp xỉ của bài báo giữ exactness thật và mất mát
  `≈0,8ε`**: `x̃ = x_QA + ε` cho luật đầu ra đúng `p` tuyệt đối,
  mất `β` là `10/149 ≈ 0,67ε` tại `ε=1/10`, tiến tới `0,8ε` khi
  `ε→0` (`5/6262` tại `ε=1/1000`) — chặn `≤ ε` của bài báo gần
  như sắc ở ví dụ này.
- **Ngoài giả thiết iid thì công thức sụp**: nếu mỗi vị trí có
  `q_j` riêng, áp nguyên ngưỡng QA thiết kế cho `q_1` vi phạm trần
  quota tới 0,32 (mất exactness) trong khi oracle LP vẫn đạt
  `β=1` ở 5/6 ca — tính tối ưu của QuotaAccept gắn chặt với
  candidate iid cùng một `q`.
- **Độ nhạy Lipschitz 1 và sắc**: nhiễu `p` một lượng `δ` (TV) theo
  hướng `e_0 − e_2` đổi `β_QA` đúng `∓δ` tại mọi
  `δ ∈ {1/100, 1/50, 1/20, 1/10}`. Số lần kiểm tra kỳ vọng bằng
  đúng `D_1` (ví dụ chuẩn: 1 → 169/25 tại `b=8`, tăng tuyến tính
  `b − 31/25` sau khi `β` đã chạm 1 — candidate thừa vẫn bị kiểm
  tra dù không còn fallback).

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 25 test, ~6 giây
python3 benchmarks/bench_quotaaccept.py    # 15 bảng, ~30 giây
```

## English summary

Exact small-case laboratory for Chen–Ding–Guo–Zhan–Ye,
*QuotaAccept: Exact and Optimal Sequential Verification for
Multi-Candidate Speculative Decoding* (arXiv:2612.31275). Pure
standard library, exact rational arithmetic throughout: the
threshold recursion is evaluated as exact piecewise-linear algebra
over `Fraction` (no bisection error), and an independent LP oracle
over all history-dependent sequential verifiers (two-phase Bland
simplex) certifies optimality. Highlights: LP optimum equals
`beta_QA` in 45/45 cases; exactness holds by full enumeration in
180/180 verifiers and the suffix identity (4) in 400/400 suffixes;
on the running example `beta_QA = 2/3, 19/24, 43/48, 283/288, 1`
for `b=1..5` while recursive rejection sampling reaches only 0.839
and equal quota splitting gets worse as `b` grows; mean relative
gain over RRS is 8.6–11.2% on random small cases (max 27.7%),
matching the paper's reported 6.2–13.8% accept-length gains; the
joint-vs-sequential gap is strict but small (mean 0.003–0.013, grid
maximum 0.06); `beta` hits 1 at finite `b` whenever `q` covers the
support of `p`, and is capped at `1 - sum_{q=0} p` otherwise; the
paper's approximate-x variant stays exactly exact with beta loss
approaching `0.8 eps`; with position-dependent draft distributions
the iid thresholds break exactness (quota violation up to 0.32)
while the LP oracle still attains `beta = 1`.

## Giấy phép

MIT.
