# Hướng dẫn đóng góp

## Cấu trúc dự án

- `mic_qc.py` là ứng dụng Tkinter hiện hành, có các tab SNR (MIC-007), Sensitivity (MIC-004), Frequency Response (MIC-005), THD (MIC-008) và Self-noise (MIC-006).
- `gen1khz.py` là tiện ích tạo tone. `mic_qc_dashboard.py` là bản dashboard cũ, không phải chương trình khởi chạy chính.
- `requirements.txt` liệt kê thư viện Python; `README.md` hướng dẫn cài đặt và quy trình đo.
- Bảng test, bản ghi WAV và báo cáo JSON có thể được lưu ở thư mục gốc. Hiện chưa có thư mục `tests/` hoặc bộ test tự động; không xem dữ liệu đo là mã nguồn.

## Lệnh phát triển và khởi chạy

Dùng Python 3 trên Linux, cần Tkinter, NumPy, công cụ PulseAudio/PipeWire Pulse và `paplay` để phát tone.

```bash
python3 -m pip install -r requirements.txt
python3 -m py_compile mic_qc.py
python3 mic_qc.py
```

Lệnh biên dịch kiểm tra cú pháp Python. Lệnh khởi chạy mở quy trình đo SNR; phép đo thực tế cần có mic USB, loa và máy đo mức âm đã hiệu chuẩn.

## Quy ước mã nguồn

Dùng 4 dấu cách để thụt lề, `snake_case` cho hàm và biến, `PascalCase` cho lớp. Viết hướng dẫn tester và chữ trên giao diện ngắn gọn bằng tiếng Việt. Khi phù hợp, giữ phần tính SNR tách khỏi callback Tkinter. Không thay đổi giả định thu 48 kHz, stereo nếu chưa cập nhật và xác nhận lại quy trình đo. Dự án chưa cấu hình công cụ định dạng hoặc phân tích mã tĩnh.

## Kiểm thử và thay đổi phép đo

Với thay đổi mã, tối thiểu hãy biên dịch cú pháp mô-đun đã sửa. Nếu thay đổi cách thu hoặc tính điểm, hãy chạy thủ công quy trình của tab tương ứng: SNR gồm signal/noise; Sensitivity gồm ba lượt; Frequency Response gồm ba chirp, tạo CSV từ mẫu golden đã duyệt và đối chiếu DUT; THD gồm ba mức SPL theo thứ tự và kiểm tra harmonic/clipping; Self-noise gồm ba capture 60 giây trong phòng ≤20 dBA, nạp sensitivity MIC-004 và nghe lại WAV để xác nhận không có click/pop bất thường. Kiểm tra kết quả từng kênh. Không kết luận đạt chỉ từ kiểm tra cú pháp hoặc từ WAV thiếu điều kiện đo đã hiệu chuẩn. Ghi rõ thiết bị, input, weighting/đường chuẩn và giả định DSP trong kết quả.

## Commit và yêu cầu gửi thay đổi

Checkout này không có lịch sử commit nên chưa xác định được quy ước commit hiện có. Dùng tiêu đề ngắn, bắt đầu bằng động từ, ví dụ: `Sửa kiểm tra capture MIC-007`. Nội dung pull request cần tóm tắt thay đổi, nêu cách xác minh, chỉ rõ phần phụ thuộc thiết bị và kèm ảnh giao diện nếu thay đổi quy trình. Không commit bản ghi hoặc báo cáo riêng tư trừ khi chúng là dữ liệu kiểm thử cần thiết và đã được rà soát.

## Cấu hình và dữ liệu đo

Chọn đúng input HK MIC và output loa trong ứng dụng. Giữ nguyên gain, DSP, vị trí và điều kiện SPL giữa lượt thu tín hiệu và lượt thu nhiễu. Mặc định lưu WAV và JSON vào thư mục đã chọn; không thêm dữ liệu này vào mã nguồn.
