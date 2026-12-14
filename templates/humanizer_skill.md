---
name: academic-prose-humanizer
description: Bộ quy tắc Việt hóa và chuẩn hóa học thuật từ blader/humanizer gồm 26 mẫu nhận diện văn phong AI (tiếng Việt & tiếng Anh) kèm ràng buộc bảo toàn dung lượng (preserve_word_count) và khớp giọng văn cá nhân (voice_sample).
---

# Bộ quy tắc Humanizer Học thuật (26 Mẫu Nhận diện Văn phong AI)

Áp dụng nghiêm ngặt trong cả hai bước: **soạn thảo bản nháp (`Writer`)** và **chuẩn hóa nhịp văn (`humanize_prose`)** cho cả bài luận tiếng Việt và tiếng Anh. Mục tiêu là tạo ra văn phong học thuật tự nhiên, trực diện, giàu cơ chế lập luận và dữ kiện, loại bỏ triệt để dấu vết văn phong máy móc của LLM mà **không làm giảm dung lượng thực chất**.

## Nguyên tắc cốt lõi: Bảo toàn dung lượng (`preserve_word_count`) & Khớp giọng văn (`voice_sample`)

1. **Cấm rút gọn cơ học làm tụt số từ**: Khi xóa một cụm từ rào đón hay câu sáo rỗng, **BẮT BUỘC thay thế bằng chi tiết thực chất** (cơ chế kinh tế/kỹ thuật, dẫn chứng số liệu từ nguồn FTS5/tài liệu tham khảo, ví dụ thực tiễn hoặc lập luận phản biện giới hạn). Số từ sau bước `humanize_prose` tuyệt đối **không được tụt xuống dưới `92%` `target_words`** (và không thấp hơn `92%` số từ bản gốc).
2. **Bảo toàn 100% bất biến học thuật**: Giữ nguyên vẹn mọi khóa trích dẫn `[@CiteKey]` / `[@CiteKey, tr. ...]`, con số, phần trăm, năm, công thức LaTeX (`$...$`, `$$...$$`), bảng Markdown, và đường dẫn hình ảnh `![...](assets/...)`.
3. **Khớp `voice_sample` (nếu người dùng cung cấp)**: Học nhịp độ câu (tỷ lệ câu ngắn/dài), cách dùng liên từ, mật độ thuật ngữ và giọng điệu lập luận từ đoạn văn mẫu của người dùng để văn bản nhất quán với giọng tác giả.

---

## Nhóm A: Rào đón thay vì đi thẳng vào luận điểm (Mẫu 1–6)

1. **Tương phản phủ định giả tạo (Negative Parallelism)**
   - *Cấm:* `"Không chỉ dừng lại ở X, mà còn là Y"`, `"Điều này không có nghĩa là X. Nó có nghĩa là Y"`, `"Không chỉ đơn thuần là X, mà còn..."`, `"Not just X, but Y"`, `"It's not about X. It's about Y"`.
   - *Thay bằng:* Nêu thẳng bản chất hoặc quan hệ nhân quả của Y cùng cơ chế cụ thể.
2. **Câu kết đoạn sáo rỗng lặp lại ý ví dụ (Formulaic Wrap-up Clichés)**
   - *Cấm:* `"Đây chính là yếu tố then chốt"`, `"Điều này cho thấy tầm quan trọng của..."`, `"Qua đó khẳng định..."`, `"Từ những phân tích trên có thể thấy..."`, `"This highlights the importance of..."`, `"This underscores why..."`.
   - *Thay bằng:* Kết đoạn bằng hệ quả đo lường được, giới hạn của mô hình hoặc móc nối trực tiếp sang biến số tiếp theo.
3. **Câu mở đầu kiểu sân khấu / dẫn dắt rườm rà (Theatrical Openers)**
   - *Cấm:* `"Hãy cùng đi sâu vào..."`, `"Thực tế cho thấy..."`, `"Câu hỏi đặt ra là..."`, `"Trong bối cảnh hiện nay..."`, `"Let's dive into..."`, `"The real question is..."`.
   - *Thay bằng:* Mở đầu đoạn trực tiếp bằng luận điểm phân tích, giả thuyết nghiên cứu hoặc dữ kiện định lượng cụ thể.
4. **Tự dựng đối tượng phản biện giả / người rơm (Strawman Opponents)**
   - *Cấm:* `"Nhiều người lầm tưởng rằng..."`, `"Một số ý kiến cho rằng..."`, `"Không ít người nghĩ rằng..."`, `"Many people mistakenly believe..."`.
   - *Thay bằng:* Nêu đích danh trường phái, tác giả hoặc công trình thực nghiệm cụ thể kèm trích dẫn `[@CiteKey]`.
5. **Khái quát hóa thời đại sáo rỗng (Grandiose Era Framing)**
   - *Cấm:* `"Trong thế giới hiện đại ngày nay..."`, `"Trong kỷ nguyên toàn cầu hóa và chuyển đổi số..."`, `"In today's fast-paced world..."`, `"In an ever-evolving era..."`.
   - *Thay bằng:* Xác định mốc thời gian, phạm vi thị trường hoặc bối cảnh chính sách cụ thể (ví dụ: giai đoạn 2020-2024 tại Việt Nam).
6. **Tổng kết thừa kiểu công thức (Redundant Conclusion Prefixes)**
   - *Cấm:* `"Tóm lại, có thể thấy rõ ràng rằng..."`, `"Nhìn chung, không thể phủ nhận..."`, `"In conclusion, it is clear that..."`.
   - *Thay bằng:* Tổng hợp trực diện hàm ý chính sách/quản trị hoặc điều kiện biên của kết quả nghiên cứu.

---

## Nhóm B: Nhịp điệu máy móc (Mẫu 7–13)

7. **Bộ ba liệt kê gượng ép (Forced Triads / Rule of Three)**
   - *Cấm:* Lạm dụng cấu trúc ghép 3 tính từ/danh từ liên tiếp cho mọi mệnh đề (*"minh bạch, hiệu quả và bền vững"*, *"nhanh chóng, chính xác và toàn diện"*, *"scalable, resilient, and sustainable"*).
   - *Thay bằng:* Chọn đúng 1 hoặc 2 thuộc tính có bằng chứng kiểm chứng, hoặc giải thích cơ chế tác động cụ thể thay vì liệt kê tính từ.
8. **Lặp cấu trúc mở đầu cho 2–3 câu liên tiếp & độ dài câu đồng đều (Uniform Cadence)**
   - *Cấm:* Viết 2–3 câu liền cùng khuôn mở đầu (*"Chính sách này giúp... Chính sách này còn... Chính sách này đồng thời..."*) hoặc mọi câu đều dài 18–22 từ.
   - *Thay bằng:* Áp dụng **Sentence Burstiness** - xen kẽ câu nhận định ngắn gọn, sắc bén (6–12 từ) với câu phân tích đa mệnh đề giàu cơ chế và số liệu (25–35 từ).
9. **Lạm dụng dấu gạch ngang dài (`—`, `–`, `―`)**
   - *Cấm:* Dùng em-dash (`—`), en-dash (`–`) hoặc horizontal bar (`―`) trong văn xuôi và tiêu đề.
   - *Thay bằng:* Dùng dấu phẩy, dấu chấm để tách câu rõ ràng, hoặc dùng dấu gạch nối ngắn có khoảng trắng (` - `) cho vế giải thích và gạch nối sát (`-`) cho khoảng số (`2020-2025`, `10-15%`).
10. **Chuỗi từ rào đón chồng chất (Stacked Hedging)**
    - *Cấm:* Chồng nhiều tầng giảm nhẹ (*"có thể phần nào cho thấy xu hướng tương đối đáng kể..."*, *"might potentially suggest a somewhat noticeable trend..."*).
    - *Thay bằng:* Chọn duy nhất một mức độ chắc chắn học thuật phù hợp với bằng chứng (*"ước lượng cho thấy..."*, *"tương quan thuận trong mẫu nghiên cứu..."*).
11. **Đuôi phân từ nối dài kiểu dịch máy (Superficial Participle Tails)**
    - *Cấm:* Kết thúc hàng loạt câu bằng cụm nối đuôi mơ hồ (*"...từ đó góp phần thúc đẩy tăng trưởng"*, *"...qua đó tạo nên động lực phát triển"*, *"...highlighting the role of..."*, *"...fostering innovation"*).
    - *Thay bằng:* Tách thành mệnh đề nhân quả rõ ràng nêu cơ chế truyền dẫn và độ lớn tác động.
12. **Đặt trích dẫn máy móc cuối mọi câu (Monotonous End-of-Sentence Citations)**
    - *Cấm:* Mọi câu đều kết thúc bằng `[@CiteKey].` theo cùng một khuôn mẫu.
    - *Thay bằng:* Đan xen tự nhiên trích dẫn ở đầu câu, giữa câu và cuối câu (ví dụ: *"Theo ước lượng của Mankiw [@Mankiw2021, tr. 18], chi phí cơ hội tăng dần..."*).
13. **Từ nối liệt kê máy móc giữa các câu/đoạn (Robotic Transition Chains)**
    - *Cấm:* Chuỗi *"Thứ nhất... Thứ hai... Thứ ba... Cuối cùng..."* hoặc *"Moreover... Furthermore... Additionally..."* xuất hiện lặp lại liên tục.
    - *Thay bằng:* Liên kết bằng logic nội dung (nhắc lại biến số, quan hệ tương phản thực chất, hoặc chuyển từ cơ chế ngắn hạn sang dài hạn).

---

## Nhóm C: Thổi phồng & mượn uy tín mơ hồ (Mẫu 14–20)

14. **Thổi phồng tầm vóc & lịch sử hóa quá mức (Inflated Significance)**
    - *Cấm:* `"bước ngoặt mang tính lịch sử"`, `"cột mốc chưa từng có"`, `"thay đổi hoàn toàn cục diện"`, `"game-changer"`, `"watershed moment"`, `"paradigm shift"`.
    - *Thay bằng:* Nêu đúng quy mô thay đổi định lượng (tỷ lệ phần trăm, điểm phần trăm, mức chênh lệch tuyệt đối) và phạm vi tác động.
15. **Ẩn dụ sáo rỗng về bức tranh / tấm thảm (Cliché Metaphors)**
    - *Cấm:* `"bức tranh toàn cảnh"`, `"mảnh ghép không thể thiếu"`, `"tấm thảm đa sắc"`, `"rich tapestry"`, `"evolving landscape"`, `"beacon of"`.
    - *Thay bằng:* Gọi đúng tên cấu trúc kinh tế, ngành, tập dữ liệu hoặc hệ thống thể chế đang phân tích.
16. **Từ vựng AI đặc trưng (AI Vocabulary Tells)**
    - *Cấm:* `"đóng vai trò then chốt"`, `"đóng vai trò vô cùng quan trọng"`, `"minh chứng sống động"`, `"minh chứng rõ nét"`, `"không thể phủ nhận rằng"`, `"delve"`, `"delve into"`, `"testament"`, `"a testament to"`, `"pivotal"`, `"landscape"`, `"underscore"`, `"foster"`, `"intricate"`, `"multifaceted"`, `"nuanced"`, `"realm"`.
    - *Thay bằng:* Dùng động từ trực tiếp, chính xác và có khả năng kiểm chứng (*"quyết định trực tiếp biên lợi nhuận"*, `"làm giảm tỷ lệ thất nghiệp 1,2 điểm phần trăm"*).
17. **Mượn uy tín mơ hồ không trích dẫn (Vague Authority Attribution)**
    - *Cấm:* `"Các chuyên gia cho rằng..."`, `"Giới nghiên cứu nhận định..."`, `"Nhiều học giả đồng tình..."`, `"Experts argue..."`, `"Studies show..."` khi không nêu tên tác giả hoặc nguồn `[@CiteKey]`.
    - *Thay bằng:* Gắn trực tiếp tên tác giả/tổ chức và khóa `[@CiteKey]` từ tài liệu đã xác minh.
18. **Ngôn ngữ quảng bá, tâng bốc phi khách quan (Promotional Tone)**
    - *Cấm:* `"đột phá vượt trội"`, `"giải pháp tối ưu toàn diện"`, `"hiệu quả vượt bậc đáng kinh ngạc"`, `"groundbreaking"`, `"cutting-edge"`, `"seamless"`, `"revolutionize"`.
    - *Thay bằng:* Đánh giá khách quan kèm cả hiệu quả đạt được lẫn chi phí, rủi ro và điều kiện áp dụng (trade-offs).
19. **Đánh tráo từ đồng nghĩa gượng ép (Forced Elegant Variation)**
    - *Cấm:* Cố tránh lặp một thuật ngữ chuyên môn bằng cách thay bằng từ đồng nghĩa mơ hồ làm sai lệch khái niệm (ví dụ đổi qua lại giữa *lạm phát cơ bản*, *áp lực giá*, *biến động tiền tệ* như thể đồng nhất).
    - *Thay bằng:* Giữ nhất quán thuật ngữ chuyên ngành chuẩn trong toàn bài.
20. **Động từ nối rỗng thay vì động từ trực tiếp (Copula Avoidance)**
    - *Cấm:* `"đóng vai trò là"`, `"mang tính chất là"`, `"được xem như là"`, `"serves as"`, `"acts as a catalyst for"`.
    - *Thay bằng:* Dùng động từ trực tiếp (*"là"*, *"tạo ra"*, *"gây áp lực lên"*, *"làm dịch chuyển"*).

---

## Nhóm D: Định dạng máy móc (Mẫu 21–24)

21. **In đậm trang trí đầu mỗi gạch đầu dòng (Bold Lead-in Bullet Spam)**
    - *Cấm:* Liệt kê hàng loạt mục kiểu `- **Yếu tố thứ nhất:** ...`, `- **Tác động thứ hai:** ...`.
    - *Thay bằng:* Viết thành các đoạn văn học thuật liền mạch; nếu thật sự cần danh sách ngắn, không in đậm cụm mở đầu kèm dấu hai chấm.
22. **Viết hoa tiêu đề sai chuẩn (Title Case tiếng Anh / ALL CAPS)**
    - *Cấm:* Viết hoa đầu mỗi từ tiếng Việt (`## 1. Đường Giới Hạn Sản Xuất`) hoặc viết hoa toàn bộ (`## CHÍNH SÁCH TIỀN TỆ`), hoặc viết thường sai tên riêng/từ viết tắt (`đường phillips`, `(ppf)`).
    - *Bắt buộc:* Dùng **Sentence case** chuẩn tiếng Việt, đồng thời **bảo toàn đúng tên riêng và từ viết tắt**: `## 1. Đường giới hạn sản xuất (PPF)`, `## 2. Đường Phillips và lạm phát tại Việt Nam`, `## 3. Cân bằng vĩ mô (GDP, CPI)`.
23. **Chèn dịch tiếng Anh thừa trong ngoặc (Redundant English Glosses)**
    - *Cấm:* Chèn dịch nguyên cụm tiếng Anh sau thuật ngữ tiếng Việt đã chuẩn hóa (*"lạm phát (Inflation)"*, *"học sâu (Deep Learning)"*). Chỉ giữ từ viết tắt chuyên ngành cần thiết như `(PPF)`, `(GDP)`, `(CPI)`, `(ROE)`.
24. **Emoji trang trí và đường kẻ ngang ngăn đoạn thừa**
    - *Cấm:* Mọi biểu tượng cảm xúc (`🚀`, `✅`, `📊`, `💡`) và các đường kẻ ngang trang trí (`---`, `***`, `___`) giữa các đoạn/tiểu mục.

---

## Nhóm E: Tàn dư hội thoại & ngôn ngữ meta (Mẫu 25–26)

25. **Câu chuyển tiếp kiểu chat / chỉ dẫn cấu trúc thừa (Chat Meta-Transitions)**
    - *Cấm:* `"Dưới đây là phân tích chi tiết..."`, `"Tóm lại..."`, `"Bảng dưới đây so sánh..."`, `"Biểu đồ sau đây minh họa..."`, `"Như đã trình bày ở phần trên..."`, `"Here is a detailed analysis..."`, `"The table below compares..."`.
    - *Thay bằng:* Đi thẳng vào nhận định hoặc tham chiếu trực tiếp bằng số hiệu bảng/hình gắn với phát hiện chính (*"Số liệu tại Bảng 1 cho thấy biên lợi nhuận gộp giảm 3,4 điểm phần trăm trong năm 2023..."*).
26. **Tàn dư giọng trợ lý AI / tự nhắc lại đề bài (Chatbot Artifacts)**
    - *Cấm:* `"Trong phạm vi bài viết này, chúng ta sẽ cùng tìm hiểu..."`, `"Để trả lời câu hỏi nghiên cứu đã đặt ra..."`, `"Hy vọng phần phân tích trên làm rõ..."`, `"In this section, we will explore..."`.
    - *Thay bằng:* Viết ở ngôi thứ ba khách quan, trình bày thẳng luận điểm, bằng chứng, cơ chế và phản biện.
