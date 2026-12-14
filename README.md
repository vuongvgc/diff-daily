# cron-cast

Hệ thống tự động chạy mỗi sáng (**05:30 AM giờ Việt Nam** qua GitHub Actions) để tạo **3 tập podcast (~20 phút/tập)** và **3 file tài liệu nguồn `.md` chuẩn NotebookLM**, sau đó tự động upload toàn bộ lên **Google Drive** theo thư mục từng ngày (`YYYY-MM-DD/`).

Bạn có thể:
1. **Nghe ngay 3 file `.mp3`** đã được chuẩn hóa âm lượng cho cabin ô tô (`loudnorm=I=-16:TP=-1.5:LRA=7`).
2. **Import thẳng 3 file `.md`** từ Google Drive vào **NotebookLM** để tạo Audio Overview bản gốc hoặc hỏi đáp chuyên sâu thêm.

---

## Cấu trúc thư mục

```text
.
├── .github/workflows/cron_cast.yml   # Pipeline chạy song song 3 tập + upload Google Drive
├── config/
│   ├── schedule_config.yaml          # Lịch xoay vòng 7 ngày + nguồn RSS chất lượng cao
│   ├── curriculum.yaml               # Lộ trình học 12 tuần (L1 -> L2 -> L3) + Track Tiếng Anh B1-B2
│   └── topic_queue.yaml              # Hàng đợi đặt hàng chủ đề ưu tiên (phát xong tự xóa)
├── scripts/get_gdrive_token.py       # Script lấy OAuth2 Refresh Token 1 lần cho Gmail cá nhân
├── src/
│   ├── config_loader.py              # Đọc YAML & quản lý state/history.json chống lặp chủ đề
│   ├── fetcher.py                    # Async RSS aggregator có retry & fallback
│   ├── scriptwriter.py               # Gemini 3 bước: Outline -> NotebookLM MD -> Dialogue 5 chương
│   ├── normalizer.py                 # Chuẩn hóa phát âm thuật ngữ kỹ thuật cho TTS Việt/Anh
│   ├── tts_engine.py                 # Pluggable TTS (edge-tts & gemini-tts) + FFmpeg post-processing
│   ├── drive_uploader.py             # Upload & upsert .mp3 + .md lên Google Drive theo ngày
│   └── main.py                       # CLI entry point (generate / publish / run-all)
├── state/
│   ├── history.json                  # Lịch sử các chủ đề đã phát (tránh lặp ngữ nghĩa)
│   └── progress.json                 # Tiến độ lộ trình học (chống trùng theo lesson_id & Spaced Repetition)
└── tests/                            # Unit tests cho normalizer, config & RSS
```

---

## Kiến trúc 2 giai đoạn (Chạy xong trong ~5–8 phút)

1. **`generate` (Matrix song song `1, 2, 3`)**:
   - Tập 1 lấy tin RSS 24h; Tập 2 & 3 xoay vòng theo ngày trong `config/schedule_config.yaml` kết hợp `state/history.json`.
   - Gemini tạo dàn ý 5 chương → tạo file tài liệu **NotebookLM `.md`** → viết kịch bản đối thoại chi tiết 5 chương (~2.600–3.000 từ) bằng Structured Output (JSON).
   - `tts_engine.py` render giọng nói (mặc định `edge-tts` 0 đồng, hoặc `gemini-tts` với cơ chế tự fallback về `edge-tts`), chèn nghỉ `350ms` giữa lượt nói và `800ms` khi chuyển chương, rồi chạy FFmpeg `loudnorm`.
2. **`publish` (`needs: generate`)**:
   - Tự động tạo (hoặc dùng lại) thư mục `YYYY-MM-DD` trong Google Drive và upload toàn bộ 3 file `.mp3` + 3 file `.md`.
   - Cập nhật `state/history.json` và commit ngược về repo (`[skip ci]`).

---

## Hướng dẫn cài đặt trong 5 phút

### Bước 1: Lấy `GEMINI_API_KEY` (Miễn phí)
1. Vào [Google AI Studio](https://aistudio.google.com/apikey) → bấm **Create API Key**.
2. Lưu lại key để điền vào GitHub Secrets.

### Bước 2: Tạo thư mục Google Drive & lấy OAuth2 Refresh Token (1 lần duy nhất)
> Dùng OAuth2 Refresh Token cho tài khoản Gmail cá nhân giúp tránh lỗi 0 GB quota của Service Account trên Drive cá nhân.

1. Tạo một thư mục tên `cron-cast` trên Google Drive của bạn, mở thư mục đó và copy **Folder ID** trên thanh URL:
   `https://drive.google.com/drive/folders/<GDRIVE_FOLDER_ID>`
2. Vào [Google Cloud Console](https://console.cloud.google.com/):
   - Tạo project mới (miễn phí) → bật **Google Drive API**.
   - Vào **APIs & Services → OAuth consent screen**: chọn External, thêm chính email Gmail của bạn vào mục **Test users**.
   - Vào **APIs & Services → Credentials → Create Credentials → OAuth client ID** → chọn **Desktop app** → tải file `client_secret.json` về máy.
3. Chạy lệnh sau tại máy local để lấy Refresh Token:
   ```bash
   pip install -r requirements.txt
   python scripts/get_gdrive_token.py path/to/client_secret.json
   ```
   Trình duyệt sẽ mở ra cho bạn đăng nhập Gmail → terminal sẽ in ra 3 giá trị: `GDRIVE_CLIENT_ID`, `GDRIVE_CLIENT_SECRET`, `GDRIVE_REFRESH_TOKEN`.

### Bước 3: Thêm Secrets trên GitHub
Vào repo GitHub của bạn → **Settings → Secrets and variables → Actions → New repository secret**, thêm 5 secrets sau:

| Secret | Mô tả |
|---|---|
| `GEMINI_API_KEY` | API key từ Google AI Studio |
| `GDRIVE_FOLDER_ID` | ID thư mục `cron-cast` trên Google Drive |
| `GDRIVE_CLIENT_ID` | Từ bước 2 |
| `GDRIVE_CLIENT_SECRET` | Từ bước 2 |
| `GDRIVE_REFRESH_TOKEN` | Từ bước 2 |

*(Tùy chọn)* Ở tab **Variables**, bạn có thể thêm `TTS_ENGINE=gemini` nếu muốn ưu tiên giọng Gemini Multi-Speaker TTS (tự động fallback sang `edge-tts` nếu hết quota).

### Bước 4: Chạy thử ngay
Vào tab **Actions → cron-cast Daily Morning Pipeline → Run workflow**.
- Có thể chọn `skip_audio = true` nếu chỉ muốn sinh 3 file `.md` đẩy lên Drive cho NotebookLM trong ~1 phút.

---

## Chạy thử trên máy local

```bash
cp .env.example .env
# Điền GEMINI_API_KEY và thông tin Google Drive vào .env

# Chỉ sinh Tập 1 để test nhanh (chưa upload Drive)
python -m src.main generate --episode 1

# Chỉ sinh file Markdown cho NotebookLM (không render MP3)
python -m src.main generate --episode all --skip-audio

# Sinh cả 3 tập và upload Google Drive
python -m src.main run-all
```
