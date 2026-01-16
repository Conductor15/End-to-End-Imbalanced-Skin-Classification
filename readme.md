# Skin Lesion Classification: Custom CNN & Production API

Dự án này tập trung vào việc xây dựng một hệ thống phân loại tổn thương da toàn diện dựa trên bộ dữ liệu **HAM10000**. Điểm nổi bật của dự án là việc giải quyết thách thức về **mất cân bằng dữ liệu (Imbalanced Data)** và xây dựng một kiến trúc mạng CNN tùy chỉnh thay vì sử dụng các mô hình có sẵn (Fine-tuning).

---

## Key Technical Features

### 1. Xử lý Dữ liệu Mất Cân Bằng (Handling Extreme Imbalance)
Bộ dữ liệu HAM10000 có sự chênh lệch rất lớn giữa các lớp (ví dụ: lớp `nv` chiếm đa số mẫu). Dự án áp dụng các kỹ thuật tiên tiến để đảm bảo mô hình không bị thiên kiến:
* **WeightedRandomSampler**: Sử dụng kỹ thuật lấy mẫu dựa trên nghịch đảo tần suất lớp để cân bằng xác suất xuất hiện của các lớp hiếm trong quá trình huấn luyện.
* **Advanced Data Augmentation**: Áp dụng `RandomErasing`, `RandomRotation`, và `RandomHorizontalFlip` để tăng tính tổng quát hóa cho các lớp thiểu số.

### 2. Kiến Trúc CNN Tùy Chỉnh (Custom Architected Model)
Thay vì sử dụng Transfer Learning, mô hình được thiết kế từ đầu với 5 khối (blocks) chuyên biệt để minh chứng cho khả năng làm chủ kiến trúc mạng:
* **Cấu trúc 5-Block**: Mỗi block gồm các lớp Conv, **SiLU Activation** (thay cho ReLU truyền thống), **BatchNorm** và **Dropout** để chống Overfitting.
* **Global Average Pooling**: Sử dụng `AdaptiveAvgPool2d` ở lớp cuối cùng giúp giảm đáng kể số lượng tham số, giúp mô hình nhẹ hơn và tránh hiện tượng quá khớp.

### 3. Hệ Thống Real-time API với FastAPI
Mô hình không chỉ dừng lại ở Notebook mà được đóng gói thành một dịch vụ web hoàn chỉnh:
* **Inference Pipeline**: Tích hợp tiền xử lý ảnh (Resize 256x256, Normalization) đồng bộ với quá trình training.
* **Confidence Score**: API trả về kết quả dự đoán cùng mức độ tin cậy (%), giúp ứng dụng web có thể xử lý các trường hợp độ chính xác thấp.

---

## Architecture



| Thành phần | Công nghệ / Tham số |
| :--- | :--- |
| **Framework** | PyTorch, FastAPI |
| **Preprocessing** | Mean/Std-based Normalization |
| **Optimizer** | Adam (Learning rate = 0.001) |
| **Scheduler** | ExponentialLR (Gamma = 0.96) |

---

## Hướng Dẫn Cài Đặt & Khởi Chạy

1.  **Cài đặt thư viện**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Khởi chạy API Server**:
    ```bash
    uvicorn model_server:app --reload --port 5000
    ```

3.  **Endpoint API**:
    * **POST** `/predict`: Gửi file ảnh (`multipart/form-data`) để nhận kết quả phân loại.

---

## Results



* **Metric**: Đạt độ chính xác (Accuracy) tập Test ~**67.62%**. Đây là con số thực tế đối với một mô hình tự thiết kế (from-scratch) trên tập dữ liệu y khoa cực kỳ mất cân bằng.
* **Early Stopping**: Mô hình được huấn luyện kèm cơ chế dừng sớm để giữ lại trọng số tốt nhất (`best_model.pth`) tại epoch có Validation Accuracy cao nhất.

---

## Danh Sách Các Lớp Dự Đoán (Class Labels)
Dự án phân loại 7 loại bệnh lý da liễu:
1. `akiec`: Actinic keratoses
2. `bcc`: Basal cell carcinoma
3. `bkl`: Benign keratosis-like lesions
4. `df`: Dermatofibroma
5. `mel`: Melanoma
6. `nv`: Melanocytic nevi (Lớp chiếm đa số)
7. `vasc`: Vascular lesions

---
**Dự án thể hiện kỹ năng về: PyTorch, FastAPI, Xử lý dữ liệu mất cân bằng và Tư duy thiết kế kiến trúc mạng Deep Learning.**