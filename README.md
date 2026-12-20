<p align="center">
  <img src="frontend/LecLens.png" alt="LecLens Logo" width="360" />
</p>

<h1 align="center">LecLens: Multimodal Video Grounding & Lecture Search Studio</h1>

<p align="center">
  <b>Hệ thống Tìm kiếm, Định vị Thời gian & Trích xuất Nội dung Video Bài giảng Đa phương thức (Multimodal Temporal Video Grounding RAG)</b><br>
  <i>Thiết kế kiến trúc Module hóa chuyên nghiệp, tối ưu hóa CPU cho máy tính xách tay cá nhân (Intel Core i5, 12GB RAM, không yêu cầu GPU rời).</i>
</p>

<p align="center">
  <a href="#6-báo-cáo-thực-nghiệm--kiểm-chuẩn-học-thuật-retrieval-benchmark"><img src="https://img.shields.io/badge/RRF%20mIoU-0.3379-2ea44f?style=flat-square" alt="mIoU"></a>
  <a href="#6-báo-cáo-thực-nghiệm--kiểm-chuẩn-học-thuật-retrieval-benchmark"><img src="https://img.shields.io/badge/RRF%20R@3%20IoU%200.3-93.33%25-0969da?style=flat-square" alt="Recall@3"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square" alt="Python Version"></a>
  <a href="#8-hướng-dẫn-cài-đặt--khởi-chạy-quickstart"><img src="https://img.shields.io/badge/ONNX%20Runtime-CPU%20Optimized-8250df?style=flat-square" alt="ONNX Runtime"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-gray?style=flat-square" alt="License"></a>
</p>

---

## Mục Lục (Table of Contents)

- [1. Tổng Quan & Động Lực Phát Triển (Overview & Motivation)](#1-tổng-quan--động-lực-phát-triển-overview--motivation)
- [2. So Sánh Tính Năng (Feature Comparison)](#2-so-sánh-tính-năng-feature-comparison)
- [3. Giao Diện Người Dùng & Minh Họa Thực Nghiệm (UI Showcase)](#3-giao-diện-người-dùng--minh-họa-thực-nghiệm-ui-showcase)
- [4. Các Trụ Cột Công Nghệ Cốt Lõi (Core Technical Pillars)](#4-các-trụ-cột-công-nghệ-cốt-lõi-core-technical-pillars)
  - [4.1. Nhánh Thị Giác & Slide OCR (Vision Branch)](#41-nhánh-thị-giác--slide-ocr-vision-branch)
  - [4.2. Nhánh Âm Thanh & ASR Siêu Tốc (Audio Branch)](#42-nhánh-âm-thanh--asr-siêu-tốc-audio-branch)
  - [4.3. Động Cơ Lập Chỉ Mục & Truy Xuất Lai (Hybrid Retrieval Engine)](#43-động-cơ-lập-chỉ-mục--truy-xuất-lai-hybrid-retrieval-engine)
  - [4.4. Tổng Hợp Câu Trả Lời & Trích Dẫn Video (Grounded RAG Synthesis)](#44-tổng-hợp-câu-trả-lời--trích-dẫn-video-grounded-rag-synthesis)
- [5. Kiến trúc hệ thống và luồng dữ liệu](#5-kiến-trúc-hệ-thống-và-luồng-dữ-liệu)
  - [5.1. Nạp và lập chỉ mục bài giảng](#51-nạp-và-lập-chỉ-mục-bài-giảng)
  - [5.2. Truy vấn và định vị đoạn video](#52-truy-vấn-và-định-vị-đoạn-video)
  - [5.3. Trạng thái và lưu trữ](#53-trạng-thái-và-lưu-trữ)
- [6. Báo Cáo Thực Nghiệm & Kiểm Chuẩn Học Thuật (Retrieval Benchmark)](#6-báo-cáo-thực-nghiệm--kiểm-chuẩn-học-thuật-retrieval-benchmark)
  - [6.1. Bảng So Sánh Các Chiến Lược Truy Xuất (Retrieval Comparison Matrix)](#61-bảng-so-sánh-các-chiến-lược-truy-xuất-retrieval-comparison-matrix)
  - [6.2. Nghiên Cứu Triệt Tiêu Thành Phần (Ablation Studies)](#62-nghiên-cứu-triệt-tiêu-thành-phần-ablation-studies)
  - [6.3. Phân Tích Kỹ Thuật: Đánh Giá Cross-Encoder Reranker Trên CPU](#63-phân-tích-kỹ-thuật-đánh-giá-cross-encoder-reranker-trên-cpu)
  - [6.4. Hướng Dẫn Tái Tạo Benchmark](#64-hướng-dẫn-tái-tạo-benchmark)
- [7. Cấu Trúc Thư Mục Chuẩn Hóa (Project Structure)](#7-cấu-trúc-thư-mục-chuẩn-hóa-project-structure)
- [8. Hướng Dẫn Cài Đặt & Khởi Chạy (Quickstart)](#8-hướng-dẫn-cài-đặt--khởi-chạy-quickstart)
- [9. Đặc Tả RESTful API (API Specification)](#9-đặc-tả-restful-api-api-specification)
- [10. Khắc Phục Sự Cố Thường Gặp (Troubleshooting & FAQs)](#10-khắc-phục-sự-cố-thường-gặp-troubleshooting--faqs)
- [11. Giấy Phép & Trích Dẫn Học Thuật (License & Citation)](#11-giấy-phép--trích-dẫn-học-thuật-license--citation)

---

## 1. Tổng Quan & Động Lực Phát Triển (Overview & Motivation)

Trong môi trường giáo dục số và nghiên cứu chuyên sâu, các bài giảng đại học, khóa học trực tuyến (MOOC) và hội thảo kỹ thuật thường có thời lượng kéo dài từ **45 phút đến hơn 2 giờ**. Khi người học cần tìm kiếm một định lý, công thức hoặc phần diễn giải cụ thể, họ gặp phải các rào cản lớn:

- **Tua video thủ công**: Tốn nhiều thời gian dò tìm trên thanh tiến trình video mà không biết chính xác vị trí bài giảng được đề cập.
- **Tìm kiếm video truyền thống (YouTube / Search Engine)**: Chỉ tìm kiếm dựa trên tiêu đề, mô tả và thẻ phân loại tổng quan; không hỗ trợ định vị chính xác mốc thời gian xuất hiện bên trong nội dung video.
- **Hệ thống Text RAG thông thường**: Chỉ xử lý văn bản phụ đề đơn thuần, bỏ qua hoàn toàn nội dung đồ thị, bảng biểu, công thức toán và tiêu đề hiển thị trên Slide bài giảng.

**Giải pháp của LecLens:**  
LecLens (Lecture Lens) là hệ thống **Multimodal Temporal Video Grounding Studio** cho phép tìm kiếm phân đoạn bài giảng bằng câu hỏi ngôn ngữ tự nhiên:
1. Đồng bộ hóa phân tích đồng thời **Lời giảng (Speech ASR)** và **Hình ảnh Slide (Vision OCR)**.
2. Ứng dụng giải thuật truy xuất lai (Hybrid Dense Vector + Sparse BM25) kết hợp thuật toán triệt tiêu thời gian (Temporal NMS).
3. Cung cấp giao diện tương tác trực quan: Người dùng nhấp vào kết quả để trình phát video **nhảy trực tiếp tới chính xác mốc thời gian** bài giảng bắt đầu, hiển thị song song ảnh chụp slide và trích dẫn minh chứng.

---

## 2. So Sánh Tính Năng (Feature Comparison)

| Tiêu chí đánh giá | YouTube Native Search | Traditional Transcript Search | Video-LLM Cloud (Gemini/GPT-4V) | **LecLens Studio** |
| :--- | :---: | :---: | :---: | :---: |
| **Định vị thời gian (tIoU)** | Không hỗ trợ | Hạn chế (cắt thô theo dòng) | Xấp xỉ (dễ lệch mốc giây) | **Chính xác (Sliding Window + NMS)** |
| **Nhận diện nội dung Slide (OCR)** | Không hỗ trợ | Không hỗ trợ | Có hỗ trợ | **RapidOCR ONNX + Text Enhancer** |
| **Khả năng chạy trên CPU Laptop** | Không áp dụng (Cloud) | Nặng nề | Yêu cầu kết nối Cloud | **Hoàn toàn tối ưu trên CPU i5** |
| **Chi phí vận hành API** | Miễn phí | Miễn phí | Chi phí cao theo phút video | **0 VNĐ (ONNX CPU + Groq Free Tier)** |
| **Độ trễ truy vấn (Query Latency)** | N/A | ~500ms | 3,000 – 10,000ms | **~75ms (Sub-100ms real-time)** |
| **Trình phát tương tác Click-to-Seek** | Không hỗ trợ | Cơ bản | Không hỗ trợ | **Hỗ trợ (Smart Scrubber + Slide Preview)** |

---

## 3. Giao Diện Người Dùng & Minh Họa Thực Nghiệm (UI Showcase)

### 3.1. Giao Diện Làm Việc Chính & Video Player Chuẩn Studio
Giao diện tối giản thiết kế theo ngôn ngữ Google Minimalist kết hợp hiệu ứng kính mờ (Glassmorphism), tích hợp khung tìm kiếm trung tâm và thanh điều khiển đa phương tiện:

<p align="center">
  <img src="docs/assets/initial_interface.png" alt="Giao diện chính LecLens" width="850" />
</p>

---

### 3.2. Định Vị Thời Gian (Temporal Video Grounding) & Slide Keyframe
Khi người dùng nhập câu hỏi (ví dụ: *"Transformer"*), hệ thống trả về thẻ kết quả gắn liền mốc thời gian phát `[45:13 - 45:29]`, điểm tin cậy, nội dung Slide trích xuất và hình ảnh slide trực quan. Người dùng có thể nhấp trực tiếp vào ảnh hoặc nút điều hướng để tua video tức thì:

<p align="center">
  <img src="docs/assets/search_results_demo.png" alt="Kết quả tìm kiếm và định vị thời gian" width="850" />
</p>

---

### 3.3. Đường Ống Nạp Dữ Liệu Đa Nguồn (Kéo Thả Video & Liên Kết YouTube)
Hỗ trợ kéo thả trực tiếp tệp video `.mp4`, `.webm` từ máy tính hoặc dán đường dẫn video YouTube để hệ thống tự động bóc tách phụ đề và lập chỉ mục:

<p align="center">
  <img src="docs/assets/video_upload_pipeline.png" alt="Đường ống nạp video và YouTube" width="850" />
</p>

---

## 4. Các Trụ Cột Công Nghệ Cốt Lõi (Core Technical Pillars)

### 4.1. Nhánh Thị Giác & Slide OCR (Vision Branch)
- **Scene-Change Keyframe Detection** (`backend/vision/vision_extractor.py`):  
  Sử dụng thư viện `PyAV` kết hợp thuật toán sai phân biểu đồ độ sáng màu (Luminance Histogram Difference) để phát hiện điểm chuyển đổi slide bài giảng. Kỹ thuật này rút gọn video 45 phút thành 20–30 slide JPEG chất lượng cao (~960p) thay vì phải quét hàng trăm nghìn khung hình liên tục.
- **RapidOCR trên ONNX Runtime CPU**:  
  Nhận diện văn bản, tiêu đề bài thuyết trình, bảng số liệu và khối sơ đồ với tốc độ thực thi chỉ vài chục mili-giây trên CPU.
- **Vietnamese Text Enhancer** (`backend/vision/vietnamese_text_enhancer.py`):  
  Động cơ phục hồi văn bản tiếng Việt chuyên biệt:
  - Sử dụng phụ đề Whisper làm *Ground Truth* đối chiếu chéo $N\text{-grams}$ thị giác – âm thanh.
  - Sửa lỗi ký tự OCR đặc thù: `d6` $\rightarrow$ `đồ`, `lurong` $\rightarrow$ `lượng`, `nudc` $\rightarrow$ `nước`.
  - Bộ lọc Watermark: Tự động loại bỏ watermark đài truyền hình hoặc đơn vị phát hành (`THANHNIEN`, `SIU`, `CHUONGTRINHONTHITHPT`) nhằm bảo toàn tiêu đề học thuật chính xác.
- **Disk Caching Metadata**:  
  Dữ liệu slide và OCR được lưu trữ tại `data/keyframes/{video_id}/`, để dùng lại khi nạp bài giảng. Sau khi chỉnh sửa metadata trên đĩa, cần nạp lại bài giảng để cập nhật chỉ mục.

---

### 4.2. Nhánh Âm Thanh & ASR Siêu Tốc (Audio Branch)
- **Groq Cloud LPU Whisper (`whisper-large-v3`)** (`backend/audio/groq_transcriber.py`):  
  Khi có API key, hệ thống có thể dùng Groq Whisper. Thời gian xử lý phụ thuộc vào độ dài âm thanh, tốc độ tải lên và thời gian phản hồi của dịch vụ.
- **Forced Vietnamese Prompting**:  
  Định hướng mô hình nhận diện chuẩn xác tiếng Việt có dấu kèm bộ từ điển thuật ngữ chuyên ngành (Machine Learning, Deep Learning, Transformer, Backpropagation, v.v.).
- **CPU Faster-Whisper Fallback** (`backend/audio/audio_transcriber.py`):  
  Tự động chuyển đổi sang `faster-whisper` (lượng tử hóa INT8 trên CPU) khi thiết bị ngoại tuyến hoặc chưa cấu hình API key.
- **YouTube Transcript Downloader**:  
  Trích xuất trực tiếp phụ đề có sẵn từ liên kết YouTube trong khoảng 1 giây.

---

### 4.3. Động Cơ Lập Chỉ Mục & Truy Xuất Lai (Hybrid Retrieval Engine)
- **Temporal Sliding Window** (`backend/audio/chunker.py`):  
  Phân đoạn dòng thời gian bài giảng thành các cửa sổ trượt dài **30 giây**, bước nhảy **15 giây** (độ gối 50%), đảm bảo ngữ cảnh của giảng viên không bị đứt đoạn.
- **Weighted Reciprocal Rank Fusion (RRF)** (`backend/core/searcher.py`)

  Hợp nhất thứ hạng của dense và BM25 với hằng số $k = 60$.
  $$S_{\text{RRF}}(q, d) = \frac{\alpha}{k + r_{\text{dense}}(d)} + \frac{1 - \alpha}{k + r_{\text{BM25}}(d)}$$
  Mỗi nhánh xếp hạng từ 1 trên các chunk khớp. Dense lấy điểm cosine dương, BM25 lấy các chunk có token truy vấn xuất hiện. Nhánh thiếu kết quả đóng góp 0. Các điểm bằng nhau nhận thứ hạng trung bình bằng nhau.
  - *Dense Semantic*: `keepitreal/vietnamese-sbert` (768-d) hoặc `all-MiniLM-L6-v2` (384-d).
  - *Sparse Lexical*: `BM25Okapi` nắm bắt các từ khóa đặc thù, tên thuật toán và ký hiệu toán học.
  - Trọng số mặc định $\alpha = 0.7$ cho thứ hạng dense và $0.3$ cho thứ hạng BM25. `alpha=0` sử dụng BM25, `alpha=1` sử dụng dense.
  - Khi truy vấn, hệ thống bỏ qua bước chấm điểm của nhánh có trọng số bằng 0 và trả 0 cho trường điểm tương ứng. Khi nạp bài giảng, hệ thống vẫn lập cả hai chỉ mục.
  - API trả `rrf_score` là điểm RRF gốc và `score = (k + 1) * rrf_score` để dùng với các điểm cộng trong RAG. `score` là điểm xếp hạng, cần được hiệu chỉnh trước khi diễn giải như xác suất đúng.
- **Temporal Non-Maximum Suppression (NMS)**:  
  Khử trùng lặp giữa các cửa sổ trượt lân cận ($\text{IoU} \ge 0.6$), đảm bảo kết quả Top-3 bao quát các mốc nội dung khác nhau.
- **Temporal Hedging ($\pm 3s$)**:  
  API hỏi đáp trả thêm mốc mở rộng 3 giây ở hai đầu. Mốc bắt đầu sớm nhất là 0.

---

### 4.4. Tổng Hợp Câu Trả Lời & Trích Dẫn Video (Grounded RAG Synthesis)
- **Grounded Answer Synthesis** (`backend/core/video_grounding_rag.py`):  
  Tổng hợp câu trả lời tự nhiên từ ngữ cảnh trích xuất, đính kèm danh sách minh chứng mốc giây cụ thể (Evidence Citations).
- **Interactive Scrubber**:  
  Nhấp vào mốc thời gian để điều hướng video tức thì kèm hiệu ứng làm nổi bật đoạn phát trên thanh thời gian.

---

## 5. Kiến trúc hệ thống và luồng dữ liệu

LecLens gồm giao diện web và backend FastAPI. Khi người dùng nạp bài giảng, backend lập chỉ mục cho từng đoạn có mốc thời gian. Mỗi câu hỏi sau đó dùng lại hai chỉ mục của bài giảng để tìm theo **ngữ nghĩa** và **từ khóa**.

### 5.1. Nạp và lập chỉ mục bài giảng

```mermaid
flowchart TB
    video["Video cục bộ"]:::source
    subs["Phụ đề SRT / VTT"]:::source
    yt["Liên kết YouTube"]:::source
    video -->|Thiếu phụ đề| asr["Nhận dạng giọng nói<br/>Groq Whisper hoặc Faster-Whisper"]
    video --> frames["Trích ảnh slide · PyAV"]
    frames --> ocr["Đọc chữ · RapidOCR"]
    asr --> transcript["Lời giảng có mốc thời gian"]
    subs --> transcript
    yt -->|Lấy phụ đề| transcript
    transcript --> chunks["Chia đoạn<br/>Cửa sổ 30 giây · Bước trượt 15 giây"]
    chunks --> merge["Ghép lời giảng và nội dung slide<br/>theo thời gian"]:::core
    ocr --> merge
    merge --> dense[("Vector ngữ nghĩa<br/>SBERT hoặc MiniLM")]:::index
    merge --> sparse[("Chỉ mục từ khóa<br/>BM25")]:::index

    classDef source fill:#f1f5f9,stroke:#94a3b8,color:#0f172a
    classDef core fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef index fill:#ccfbf1,stroke:#0d9488,color:#134e4a
```

Mỗi đoạn lưu thời gian bắt đầu, kết thúc và lời giảng. Khi có ảnh slide, hệ thống dùng trung điểm của đoạn để chọn ảnh tương ứng. Tiêu đề, chữ OCR và lời giảng được ghép thành **một văn bản chung** cho cả hai chỉ mục. Nếu thiếu văn bản OCR, hệ thống dùng từ khóa đã lưu cho slide nếu có. Khi thiếu cả tiêu đề, chữ và từ khóa slide, hai chỉ mục chỉ dùng lời giảng.

### 5.2. Truy vấn và định vị đoạn video

Giao diện gửi câu hỏi đến `POST /api/rag/ask`. Bộ điều phối `VideoGroundingRAG` tạo tối đa bốn phiên bản truy vấn, tính cả câu gốc. Mỗi phiên bản đi qua cùng một quy trình tìm kiếm.

```mermaid
flowchart TB
    question["Câu hỏi của người học"]:::source
    question --> parse["Phân tích ý định và mở rộng truy vấn"]
    subgraph retrieval["Tìm kiếm cho từng truy vấn"]
        dense["Xếp hạng theo ngữ nghĩa<br/>Cosine similarity"]
        sparse["Xếp hạng theo từ khóa<br/>BM25"]
        dense --> fusion["Hợp nhất thứ hạng · Weighted RRF<br/>k = 60 · α = 0,7"]:::core
        sparse --> fusion
        fusion --> nms["Lọc đoạn chồng lấn · Temporal NMS<br/>Ngưỡng IoU = 0,6"]
    end
    parse --> dense
    parse --> sparse
    nms -->|Tối đa 6 đoạn mỗi truy vấn| aggregate["Gộp kết quả và cộng điểm<br/>khớp thuật ngữ, tiêu đề và OCR"]
    aggregate --> select["Chọn đoạn chính và xét ghép đoạn liền kề"]
    select --> answer["Tạo câu trả lời theo mẫu<br/>và trích lời giảng"]
    answer --> player["Hiển thị mốc thời gian, trích dẫn<br/>và ảnh slide nếu có"]:::output

    classDef source fill:#f1f5f9,stroke:#94a3b8,color:#0f172a
    classDef core fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef output fill:#ccfbf1,stroke:#0d9488,color:#134e4a
```

API `POST /api/search` cũng sử dụng quy trình tìm kiếm trong khung trên. Endpoint này nhận một truy vấn và trả trực tiếp danh sách đoạn sau Temporal NMS, kèm điểm và từ khóa khớp.

**Mốc phát và mốc trích dẫn.** Trình phát dùng `start` và `end` của đoạn chính. Phản hồi RAG còn cung cấp `hedged_start` và `hedged_end` để mở rộng mỗi đầu tối đa 3 giây. Hệ thống ước lượng mốc của từng câu trích dẫn bằng cách chia đều thời lượng đoạn cho số câu.

### 5.3. Trạng thái và lưu trữ

| Dữ liệu | Vị trí | Cách sử dụng |
| --- | --- | --- |
| Bài giảng đang mở | `current_state` trong RAM | Mỗi tiến trình backend giữ một bài giảng cùng hai bộ xử lý tìm kiếm và hỏi đáp. Nạp bài mới sẽ thay thế bài đang mở trong tiến trình đó. |
| Video tải lên | `data/uploads/` | Cung cấp tệp cho trình phát và các bước xử lý âm thanh, hình ảnh. |
| Ảnh slide và kết quả OCR | `data/keyframes/<video_id>/` | Lưu ảnh JPEG và metadata để dùng lại khi nạp cùng video. |
| Vector của các đoạn | `data/cache/*.npz` | Tái sử dụng embedding khi khóa mô hình và nội dung lập chỉ mục trùng khớp. |

Các điểm vào trong mã nguồn gồm [khởi tạo bài giảng](backend/state.py), [lập chỉ mục đa phương thức](backend/core/multimodal_indexer.py), [xếp hạng và lọc đoạn](backend/core/searcher.py) và [điều phối hỏi đáp](backend/core/video_grounding_rag.py).

---

## 6. Báo Cáo Thực Nghiệm & Kiểm Chuẩn Học Thuật (Retrieval Benchmark)

Bộ mẫu gồm **30 câu hỏi** trong [benchmark_ground_truth.json](data/samples/benchmark_ground_truth.json) và **29 đoạn** từ [một bài giảng tiếng Việt](data/samples/machine_learning_intro_vi.srt). Mỗi truy vấn tìm các khoảng thời gian trong cùng bài giảng. Phép đo chỉ đánh giá tìm kiếm trên phụ đề sau Temporal NMS. OCR, bước tổng hợp RAG và sai số nhận dạng tiếng nói chưa được đánh giá riêng.

Độ chính xác định vị thời gian 1D được đo đạc qua chỉ số **Temporal Intersection over Union (tIoU)**:
$$\text{tIoU} = \frac{|P \cap GT|}{|P \cup GT|} = \frac{\max(0, \min(p_e, g_e) - \max(p_s, g_s))}{(p_e - p_s) + (g_e - g_s) - \text{Inter}}$$

---

### 6.1. Bảng So Sánh Các Chiến Lược Truy Xuất (Retrieval Comparison Matrix)

[Kết quả lần chạy trên CPU](data/benchmark_comparison_report.json) gồm 5 cấu hình. Độ trễ tính từ lúc gọi hàm tìm kiếm đến khi nhận danh sách đoạn sau khi khởi động mô hình. Thời gian nạp bài giảng và lập chỉ mục được loại khỏi phép đo.

| Phương Thức Truy Xuất | Cấu Hình / Mô Hình | mIoU | Recall@1<br>(tIoU $\ge$ 0.3) | Recall@1<br>(tIoU $\ge$ 0.5) | Recall@3<br>(tIoU $\ge$ 0.3) | Recall@3<br>(tIoU $\ge$ 0.5) | Latency p50 | Latency p90 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 | BM25Okapi | 0.4142 | 90.00% | 23.33% | 96.67% | 26.67% | 0.31 ms | 0.35 ms |
| MiniLM-L6-v2 | all-MiniLM-L6-v2 | 0.3140 | 70.00% | 20.00% | 90.00% | 26.67% | 13.66 ms | 15.07 ms |
| Vietnamese SBERT | keepitreal/vietnamese-sbert | 0.3276 | 70.00% | 20.00% | 90.00% | 26.67% | 75.40 ms | 95.22 ms |
| Weighted RRF (α = 0,5) | Vietnamese SBERT + BM25 | 0.3942 | 86.67% | 23.33% | 93.33% | 26.67% | 65.42 ms | 83.59 ms |
| **Weighted RRF (α = 0,7, mặc định)** | Vietnamese SBERT + BM25 | 0.3379 | 73.33% | 20.00% | 93.33% | 26.67% | 59.88 ms | 79.69 ms |

BM25 đạt mIoU cao nhất trên bộ mẫu này. Ở ngưỡng tIoU 0,5, cả 5 cấu hình đều tìm được đoạn phù hợp trong Top 3 cho **8/30 câu hỏi**. Cần thêm bài giảng và câu hỏi để đánh giá khả năng khái quát.

---

### 6.2. Nghiên Cứu Triệt Tiêu Thành Phần (Ablation Studies)

| Thành Phần Tối Ưu | Tác Động Định Lượng | Phân Tích Ý Nghĩa Kỹ Thuật |
| :--- | :---: | :--- |
| **Temporal NMS ($\text{IoU} \ge 0.6$)** | Đa dạng hóa Top-3 | Khử trùng lặp giữa các cửa sổ trượt gối đầu 15s. Tránh tình trạng Top-3 chỉ xoay quanh cùng một khoảng thời gian hẹp. |
| **Vietnamese Text Enhancer (OCR)** | Chuẩn hóa thuật ngữ | Phục hồi dấu thanh chính xác (`d6` $\rightarrow$ `đồ`, `sanluong` $\rightarrow$ `sản lượng`), loại bỏ nhiễu watermark nhà đài. |
| **Temporal Hedging ($\pm 3s$)** | Trải nghiệm phát video | Cung cấp mốc tùy chọn cho trình phát để lấy thêm ngữ cảnh. |

---

### 6.3. Phân Tích Kỹ Thuật: Đánh Giá Cross-Encoder Reranker Trên CPU

LecLens hiện không dùng Cross-Encoder. Sau Weighted RRF và Temporal NMS, nhánh hỏi đáp cộng điểm theo mức độ khớp thuật ngữ, tiêu đề và chữ OCR. Benchmark ở mục 6.1 kết thúc trước bước cộng điểm này.

---

### 6.4. Hướng Dẫn Tái Tạo Benchmark

Chạy lại năm cấu hình trên cùng bộ mẫu bằng lệnh sau.
```powershell
python scripts/run_retrieval_comparison.py
```
> Báo cáo tổng hợp theo cấu hình và phân vị độ trễ (p50, p90) được lưu tại `data/benchmark_comparison_report.json`.

---

## 7. Cấu Trúc Thư Mục Chuẩn Hóa (Project Structure)

Dự án được tổ chức theo kiến trúc **FastAPI Enterprise Architecture** phân tách rõ ràng trách nhiệm (*Separation of Concerns*):

```
LecLens/
├── backend/                     # API Backend & Động cơ AI (Modularized Architecture)
│   ├── core/                    # AI Core: Search, Embedding, Multimodal Indexing, Grounding RAG
│   │   ├── searcher.py          # Hybrid Search Engine (Vector + BM25 + Temporal NMS)
│   │   ├── temporal.py          # Tính tIoU cho NMS và benchmark
│   │   ├── embedder.py          # Quản lý Text Embedding & Disk Caching (.npz)
│   │   ├── multimodal_indexer.py# Hợp nhất đa phương thức (Speech + Slide OCR + Keyframe)
│   │   ├── video_grounding_rag.py# RAG Grounding Synthesis & Evidence Citations
│   │   └── query_parser.py      # Phân tích câu hỏi & mở rộng đa truy vấn
│   ├── vision/                  # Thị giác & Slide OCR (ONNX CPU)
│   │   ├── vision_extractor.py  # Keyframe Scene Detection (PyAV) & RapidOCR ONNX
│   │   └── vietnamese_text_enhancer.py # Phục hồi dấu tiếng Việt & chuẩn hóa thuật ngữ Slide
│   ├── audio/                   # Âm thanh, ASR & Phụ đề
│   │   ├── chunker.py           # Cắt cửa sổ trượt thời gian (Sliding Window 30s/15s)
│   │   ├── subtitle_parser.py   # Phân tích cú pháp phụ đề (.srt, .vtt)
│   │   ├── audio_transcriber.py # Trích xuất âm thanh, YouTube & Faster-Whisper CPU
│   │   └── groq_transcriber.py  # Nhận dạng tiếng nói qua Groq Whisper
│   ├── evaluation/              # Đánh giá & Benchmark học thuật
│   │   ├── grounding_eval.py    # Đo lường mIoU, Recall@k benchmark học thuật
│   │   └── annotation_manager.py# Quản lý gán nhãn và xuất dataset CSV
│   ├── routers/                 # Bộ điều hướng API theo controller chuyên biệt
│   │   ├── search.py            # Endpoints: /api/search, /api/rag/ask, /api/subtitles
│   │   ├── media.py             # Endpoints: /api/upload, /api/load-sample, /api/youtube, stream
│   │   └── system.py            # Endpoints: /api/status, /api/samples, /api/groq, benchmark
│   ├── schemas.py               # Pydantic Request & Response Data Models
│   ├── state.py                 # Singleton App State & Khởi tạo Engine tập trung
│   ├── config.py                # Cấu hình hệ thống, đường dẫn thư mục, mô hình & logger
│   ├── main.py                  # FastAPI Application Gateway (< 90 dòng)
│   └── __init__.py              # Public Package Exports & Backward-compatibility aliases
│
├── frontend/                    # Giao diện Web Studio (Google-style Minimalist)
│   ├── index.html               # Cấu trúc HTML5 ngữ nghĩa
│   ├── style.css                # Hệ thống CSS Design System & Glassmorphism
│   ├── app.js                   # Logic trình phát video, RAG rendering & Scrubber
│   ├── favicon.ico              # Favicon đa độ phân giải cho mọi trình duyệt
│   ├── favicon.svg              # Favicon vector sắc nét tuyệt đối
│   ├── apple-touch-icon.png     # Biểu tượng App bo góc (Squircle) cho iOS / macOS
│   ├── site.webmanifest         # Cấu hình PWA Web Manifest
│   ├── LecLens.png              # Header Brand Logo chính thức
│   └── Groq.png                 # Groq LPU Integration Badge Logo
│
├── data/                        # Lưu trữ dữ liệu bền vững (Được bảo vệ trong .gitignore)
│   ├── samples/                 # Video & phụ đề bài giảng mẫu
│   ├── keyframes/               # Ảnh Slide Keyframes & metadata OCR theo video
│   ├── cache/                   # Bộ nhớ đệm embeddings (.npz)
│   └── uploads/                 # Video và file phụ đề người dùng tải lên
│
├── docs/                        # Tài liệu hướng dẫn & tài nguyên ảnh minh họa
│   └── assets/                  # Ảnh chụp màn hình và diagram kiến trúc
│
├── tests/                       # Bộ kiểm thử tự động (Unit Test Suite - 100% Pass)
│   ├── test_parser.py           # Kiểm thử parser phụ đề
│   ├── test_search.py           # Kiểm thử hybrid search
│   ├── test_rag.py              # Kiểm thử Video Grounding RAG pipeline
│   ├── test_vision.py           # Kiểm thử Vision & Slide OCR
│   └── test_benchmark.py        # Chạy benchmark 30 câu hỏi
│
├── scripts/                     # Kịch bản tiện ích & Offline Data Processing
├── execute.py                   # Script khởi chạy 1 chạm (tự phát hiện cổng trống & mở Web)
├── requirements.txt             # Danh sách thư viện phụ thuộc hoàn chỉnh
├── CODEBASE_DOCUMENTATION.md    # Tài liệu kỹ thuật chi tiết toàn bộ hàm & luồng gọi
└── README.md                    # Tài liệu tổng quan dự án
```

---

## 8. Hướng Dẫn Cài Đặt & Khởi Chạy (Quickstart)

### 8.1. Yêu Cầu Môi Trường
- **Hệ điều hành**: Windows 10/11, macOS, hoặc Linux.
- **Python**: Phiên bản `3.10` hoặc `3.11` (Khuyến nghị).
- **Phần cứng tối thiểu**: CPU 4 nhân (Intel Core i5 hoặc AMD Ryzen 5), 8GB RAM, không yêu cầu GPU rời.

### 8.2. Cài Đặt Các Gói Phụ Thuộc
Khởi tạo môi trường ảo và cài đặt thư viện qua pip:
```powershell
# Khởi tạo và kích hoạt virtual environment (tùy chọn)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Cài đặt toàn bộ thư viện cần thiết
pip install -r requirements.txt
```

### 8.3. Khởi Chạy Ứng Dụng (1-Click Execution)
Chạy script tự động hóa khởi chạy:
```powershell
python execute.py
```
> [!NOTE]
> `execute.py` sẽ tự động:
> 1. Quét tìm cổng mạng khả dụng (bắt đầu từ cổng `8000`, nếu bận sẽ tự chuyển sang `8001`, `8002`,...).
> 2. Khởi động FastAPI server chạy trên Uvicorn.
> 3. Tự động mở trình duyệt web mặc định trỏ tới `http://127.0.0.1:8000`.

### 8.4. Cấu Hình Groq Whisper Siêu Tốc (Khuyên Dùng)
Để sử dụng Groq Whisper cho video tải lên, thực hiện các bước sau.
1. Đăng ký tài khoản miễn phí tại [Groq Cloud Console](https://console.groq.com/keys) và tạo API Key.
2. Mở giao diện LecLens trên trình duyệt, bấm vào huy hiệu **Groq** ở góc trên bên phải màn hình.
3. Dán API Key và bấm **Lưu & Kích Hoạt**. Hệ thống sẽ lưu trữ an toàn trong cấu hình cục bộ của bạn.

### Dịch Việt–Anh và Anh–Việt (MarianNMT INT8)

Hai model dịch chạy trên CPU qua CTranslate2:

| Khóa API | Model | Tokenizer |
| :--- | :--- | :--- |
| `vi2en` | `HungNguyen29/MarianNMT-vi2en-ct2-int8` | `HungNguyen29/MarianNMT-PhoMT_vi2en` |
| `en2vi` | `HungNguyen29/MarianNMT-en2vi-ct2-int8` | `HungNguyen29/MarianNMT-PhoMT_en2vi` |

Model được tải khi có yêu cầu dịch đầu tiên và lưu trong `data/cache/huggingface/`.
Để tải trước cả hai model cho sử dụng ngoại tuyến:

```powershell
python scripts/download_translation_models.py
```

Sau khi tải xong, có thể buộc sử dụng cache khi chạy ngoại tuyến:

```powershell
$env:HF_HUB_OFFLINE = "1"
python execute.py
```

Các repo hiện công khai. Nếu cần xác thực, đặt `HF_TOKEN` trong biến môi trường
của tiến trình; không đưa token vào mã nguồn. API `GET /api/translation/models`
liệt kê model; `POST /api/translate` nhận JSON như sau:

```json
{"model_key": "vi2en", "texts": ["Học máy là gì?"]}
```

Kết quả nằm trong `translations`, giữ nguyên thứ tự đầu vào. Dùng `en2vi` cho
chiều ngược lại. Mỗi yêu cầu nhận 1–32 đoạn; mỗi đoạn tối đa 512 token.
Văn bản vượt giới hạn trả lỗi 422 để người gọi chia nhỏ, tránh cắt mất nội dung.
Các model dịch được đăng ký riêng với model embedding phục vụ tìm kiếm.

### 8.5. Chạy Bộ Kiểm Thử Tự Động (Unit Tests)
Chạy bộ kiểm thử bằng lệnh sau.
```powershell
python -m unittest discover tests
```

---

Để xem trước kết quả chuẩn hóa OCR từ cache, chạy `python scripts/test_pipeline.py <video_id>`. Lệnh `python scripts/update_metadata.py <video_id>` ghi lại tiêu đề và từ khóa cho bài giảng đã chọn. Nạp lại bài giảng để cập nhật kết quả tìm kiếm.

## 9. Đặc Tả RESTful API (API Specification)

Khi ứng dụng đang chạy, có thể truy cập tài liệu tương tác Swagger UI tại:
`http://127.0.0.1:8000/docs` hoặc ReDoc tại `http://127.0.0.1:8000/redoc`.

| Method | Đường Dẫn Endpoint | Mô Tả Chức Năng | Tham Số Chính |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/search` | Tìm kiếm và định vị phân đoạn video | `query`, `top_k`, `alpha` |
| `POST` | `/api/rag/ask` | Video Grounding RAG: Trả lời kèm trích dẫn | `query`, `alpha`, `use_query_expansion` |
| `GET` | `/api/samples` | Danh sách video bài giảng mẫu có sẵn | Không |
| `POST` | `/api/load-sample` | Nạp và lập chỉ mục video mẫu | `sample_key` |
| `POST` | `/api/upload` | Tải lên video mới (`.mp4`, `.webm`) | `video_file`, `subtitle_file` (Multipart FormData) |
| `POST` | `/api/youtube/load` | Nạp video và bóc tách phụ đề từ YouTube | `url` |
| `GET` | `/api/video-stream/{video_id}` | Streaming video bài giảng hỗ trợ byte-range | `video_id` |
| `GET` | `/api/status` | Kiểm tra tình trạng nạp video và số lượng chunk | Không |
| `POST` | `/api/groq/config` | Lưu Groq API Key | `api_key` |
| `POST` | `/api/benchmark/run` | Chạy benchmark trên bộ câu hỏi mẫu | `top_k`, `alpha` |

---

## 10. Khắc Phục Sự Cố Thường Gặp (Troubleshooting & FAQs)

<details>
<summary><b>1. Cổng 8000 bị báo bận hoặc xung đột với ứng dụng khác?</b></summary>
<p>
LecLens tích hợp cơ chế dò tìm cổng thông minh trong <code>execute.py</code>. Nếu cổng 8000 đang được một tiến trình khác sử dụng, script sẽ tự động chuyển sang 8001, 8002... Người dùng chỉ cần khởi chạy bằng lệnh:
<pre><code>python execute.py</code></pre>
</p>
</details>

<details>
<summary><b>2. Khi không có Groq API Key thì hệ thống hoạt động thế nào?</b></summary>
<p>
Khi không có Groq API Key, LecLens sẽ tự động kích hoạt chế độ Fallback sử dụng <code>faster-whisper</code> (INT8 Quantization) chạy hoàn toàn trên CPU máy tính cá nhân. Ngoài ra, người dùng cũng có thể nhập trực tiếp video đã có sẵn tệp phụ đề <code>.srt</code> hoặc <code>.vtt</code>.
</p>
</details>

<details>
<summary><b>3. Vì sao video tải lên không xuất hiện ảnh Slide Keyframe?</b></summary>
<p>
LecLens sử dụng thuật toán phát hiện chuyển cảnh (Scene Change Detection). Nếu video là dạng phỏng vấn người nói không có slide chuyển động, số lượng keyframe phát hiện sẽ ít hơn. Đối với video bài giảng slide trình chiếu, toàn bộ các slide được tự động trích xuất và lưu trữ trong thư mục <code>data/keyframes/{video_id}/</code>.
</p>
</details>

<details>
<summary><b>4. Các tệp video mẫu lớn có bị đẩy lên GitHub không?</b></summary>
<p>
File <code>.gitignore</code> của dự án đã được cấu hình chặt chẽ để bỏ qua toàn bộ tệp media lớn (<code>*.mp4</code>, <code>*.mkv</code>, <code>*.webm</code>, v.v.), đảm bảo dung lượng repository luôn nhẹ và không vi phạm giới hạn 100MB của GitHub.
</p>
</details>

---

## 11. Giấy Phép & Trích Dẫn Học Thuật (License & Citation)

Dự án được phân phối dưới giấy phép **MIT License**. Bạn được toàn quyền sử dụng, sửa đổi và tích hợp vào các dự án học thuật hoặc thương mại.

Trích dẫn học thuật:

```bibtex
@software{LecLens2026,
  author = {Nguyen Huu Khanh Hung},
  title = {LecLens: Multimodal Video Grounding and Lecture Search Studio},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/HungHiHung10/LecLens}
}
```

<p align="center">
  LecLens Project © 2026. All rights reserved.
</p>
