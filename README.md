# HK MIC Audio Tests

Ứng dụng Tkinter trên Linux có năm tab: **SNR · MIC-007**, **Sensitivity · MIC-004**, **Frequency Response · MIC-005**, **THD · MIC-008**, và **Self-noise · MIC-006**. Các phép đo dùng luồng stereo 48 kHz từ USB, `parecord` để thu và `paplay` để phát tone/chirp.

## Chạy ứng dụng

Cần Python 3, Tkinter, NumPy, `pactl`, `parecord` và `paplay` (PulseAudio/PipeWire Pulse utilities).

```bash
python3 -m pip install -r requirements.txt
python3 mic_qc.py
```

## Tab SNR · MIC-007

Wizard xác nhận setup, hiệu chuẩn tone 1 kHz tại 94 ± 1 dB SPL bằng sound level meter, thu 10 giây tone-on và 10 giây noise-only. Kết quả A-weighted SNR hiển thị riêng từng kênh; PASS cần cả hai kênh ≥55 dBA. Mục tiêu thiết kế trong test plan là 61–63 dBA; hãng công bố 64 dBA. WAV và JSON lưu vào thư mục đã chọn.

## Tab Sensitivity · MIC-004

Đặt DUT cách loa 1 m, góc 0°, trường tự do; hiệu chuẩn tone 1 kHz đến 94 ± 1 dB SPL. Ứng dụng tự thu ba lần, mỗi lần 10 giây stereo, rồi tính RMS dBFS và sensitivity theo `S(dBFS/Pa) = Loutput(dBFS RMS) − 20 log10(p / 1 Pa)`. Mức tham chiếu mặc định là −26 dBFS/Pa; PASS khi trung bình của mỗi kênh nằm trong ±3 dB quanh mức tham chiếu. WAV evidence và JSON được lưu riêng.

## Tab Frequency Response · MIC-005

Hiệu chuẩn mức 94 ± 1 dB SPL tại 1 kHz, sau đó phát chirp logarithmic 100 Hz–16 kHz và thu ba lần. Ứng dụng vẽ đáp tuyến trung bình hai kênh, chuẩn hóa tại 1 kHz. Sau khi đo mẫu golden đã được duyệt, bấm **Tạo CSV đường chuẩn từ kết quả đo hiện tại**; chương trình lưu trung bình CH1/CH2 thành 49 điểm với header `frequency_hz,reference_db`. Để chấm DUT, nạp đường chuẩn này trước khi chạy ba lượt mới. CSV khác cũng cần header trên và phải bao phủ 100 Hz–16 kHz. `reference_db` được chuẩn hóa lại tại 1 kHz. 300 Hz–8 kHz phải nằm trong ±3 dB; trên 100 Hz–16 kHz không được suy giảm quá 6 dB. Không có đường chuẩn thì kết quả chỉ mang tính tham khảo và không được chấm PASS.

## Tab THD · MIC-008

Xác nhận nguồn âm độ méo thấp và meter; đo tuần tự tại 94, 104, rồi 114 dB SPL. Mỗi mức phát sine 1 kHz và thu 10 giây. Ứng dụng ước lượng tone cơ bản, tính THD từ harmonic bậc 2–10 riêng cho từng kênh và phát hiện mẫu PCM hard-clipped. PASS yêu cầu THD ≤1% tại 94 dB SPL, ≤3% tại 104 dB SPL và không clipping tại cả ba mức. Tại 114 dB SPL không có giới hạn THD trong test plan; chỉ kiểm tra clipping. Kết quả cũng chịu méo của loa/fixture và DSP.

## Tab Self-noise · MIC-006

Đo ambient bằng sound level meter đã hiệu chuẩn và chỉ bắt đầu khi phòng ≤20 dBA, không có nguồn âm bên ngoài. Nạp báo cáo MIC-004 của DUT hoặc nhập sensitivity riêng cho CH1/CH2, sau đó thu ba lượt liên tiếp, mỗi lượt 60 giây, không phát tone. Ứng dụng báo RMS dBFS, digital noise dBFS(A), ước tính equivalent noise dB SPL(A), và ước tính SNR theo SPL tín hiệu tham chiếu (mặc định 94 dB SPL). PASS yêu cầu ambient ≤20 dBA, SNR ước tính ≥55 dBA ở cả hai kênh và tester xác nhận khi nghe lại WAV không có click/pop/nhiễu bất thường. Độ nhạy MIC-004 đo ở 1 kHz chỉ hỗ trợ quy đổi ước tính; phép thu vẫn bao gồm ambient còn lại và không tách riêng nhiễu điện tử của microphone. Nghe lại các WAV bằng trình phát âm thanh ngoài ứng dụng trước khi đánh dấu xác nhận.

## Giới hạn phép đo

Luồng USB có hai kênh đã qua DSP; không thể dùng kết quả để kết luận đặc tính raw riêng từng capsule. Đáp tuyến còn chịu ảnh hưởng của loa và phòng nếu đường chuẩn không hiệu chỉnh fixture. Giữ nguyên gain, DSP/AGC, vị trí và audio route trong mỗi phép đo; ứng dụng không tự hiệu chuẩn SPL và không kèm đường chuẩn giả lập.
