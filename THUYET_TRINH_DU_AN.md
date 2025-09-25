# 🎯 THUYẾT TRÌNH DỰ ÁN TEXT CLASSIFICATION

## **1. TỔNG QUAN DỰ ÁN**

**Mục tiêu:** Xây dựng hệ thống phân loại văn bản tiếng Việt sử dụng kết hợp 3 thuật toán Machine Learning khác nhau để đạt độ chính xác cao.

**Dữ liệu:**
- **Training:** 16 file văn bản (X1.txt → X16.txt) - mỗi class có 1 file
- **Testing:** 634 văn bản cần phân loại từ `predict.csv`

---

## **2. KIẾN TRÚC HỆ THỐNG**

```
📊 Dữ liệu đầu vào
    ↓
🔄 3 Thuật toán song song:
    ├── TF-IDF + SVM
    ├── TF-IDF + Naive Bayes  
    └── SentenceTransformer + Centroid
    ↓
🗳️ Voting/Ensemble
    ↓
📊 Kết quả cuối cùng
```

---

## **3. CHI TIẾT CÁC THUẬT TOÁN**

### **🔹 Thuật toán 1: TF-IDF + SVM**

**TF-IDF (Term Frequency-Inverse Document Frequency):**
- **Mục đích:** Chuyển đổi văn bản thành vector số
- **Công thức:** `TF-IDF(t,d) = TF(t,d) × IDF(t)`
- **Tham số:** 
  - `ngram_range=(1,2)`: Sử dụng unigram và bigram
  - `min_df=2`: Từ phải xuất hiện ít nhất 2 lần
  - `max_df=0.9`: Từ không được xuất hiện quá 90% documents

**SVM (Support Vector Machine):**
- **Loại:** LinearSVC với C=1.0
- **Ưu điểm:** Hiệu quả với dữ liệu text, ít overfitting
- **Confidence:** Sử dụng `decision_function()` để tính độ tin cậy

### **🔹 Thuật toán 2: TF-IDF + Complement Naive Bayes**

**Complement Naive Bayes:**
- **Ưu điểm:** Hoạt động tốt với dữ liệu imbalanced
- **Tham số:** `alpha=0.5` (smoothing)
- **Pipeline:** Tự động kết hợp TF-IDF + CNB
- **Confidence:** Sử dụng `predict_proba()` trực tiếp

### **🔹 Thuật toán 3: SentenceTransformer + Centroid**

**SentenceTransformer:**
- **Model:** `paraphrase-multilingual-MiniLM-L12-v2`
- **Ưu điểm:** Hiểu ngữ nghĩa tiếng Việt, không cần training
- **Vector size:** 384 dimensions

**Centroid Classification:**
- **Bước 1:** Encode tất cả văn bản training thành embeddings
- **Bước 2:** Tính centroid (trung bình) cho mỗi class
- **Bước 3:** So sánh văn bản test với centroids bằng cosine similarity
- **Công thức:** `similarity = cosine(v_test, centroid_class)`

---

## **4. ENSEMBLE VOTING**

**Chiến lược kết hợp:**

```python
# Nếu có ít nhất 2/3 thuật toán đồng ý
if majority_votes >= 2:
    final_prediction = majority_class
    confidence = max(confidences)
else:
    # Chọn thuật toán có confidence cao nhất
    final_prediction = best_model_prediction
    confidence = best_model_confidence
```

**Ưu điểm:**
- Giảm overfitting
- Tăng độ chính xác
- Xử lý được trường hợp hòa

---

## **5. KẾT QUẢ VÀ ĐÁNH GIÁ**

**Output files:**
- `predictions.csv`: Kết quả dạng bảng
- `predictions.json`: Kết quả dạng JSON

**Cấu trúc kết quả:**
```json
{
  "item_id": "1.1_co_ban",
  "text": "Nội dung văn bản...",
  "svm_pred": "X15",
  "cnb_pred": "X15", 
  "emb_pred": "X14",
  "final_pred": "X15",
  "confidence": 0.966
}
```

---

## **6. CÔNG NGHỆ SỬ DỤNG**

**Python Libraries:**
- **pandas, numpy:** Xử lý dữ liệu
- **scikit-learn:** Machine Learning algorithms
- **sentence-transformers:** Deep learning embeddings
- **huggingface-hub:** Model management

**Môi trường:**
- Python 3.11
- Virtual environment (venv)
- Windows 10

---

## **7. ĐIỂM MẠNH CỦA HỆ THỐNG**

✅ **Đa dạng thuật toán:** Kết hợp 3 phương pháp khác nhau
✅ **Xử lý tiếng Việt:** Sử dụng multilingual model
✅ **Ensemble learning:** Tăng độ chính xác
✅ **Confidence scoring:** Đánh giá độ tin cậy
✅ **Scalable:** Dễ mở rộng thêm thuật toán

---

## **8. HƯỚNG PHÁT TRIỂN**

🚀 **Có thể cải thiện:**
- Thêm thuật toán Deep Learning (BERT, RoBERTa)
- Tối ưu hyperparameters
- Cross-validation với dữ liệu lớn hơn
- Real-time prediction API

---

## **9. PHÂN TÍCH CHI TIẾT CÁC THUẬT TOÁN**

### **TF-IDF - CHUYỂN ĐỔI VĂN BẢN THÀNH SỐ**

#### **Bước 1: Tokenization (Tách từ)**
```python
# Ví dụ văn bản: "học máy học là công nghệ mới"
# 1-gram: ["học", "máy", "học", "là", "công", "nghệ", "mới"]
# 2-gram: ["học máy", "máy học", "học là", "là công", "công nghệ", "nghệ mới"]
```

#### **Bước 2: Tính Term Frequency (TF)**
```python
# Document: "học máy học"
# TF("học") = 2/3 = 0.67  (xuất hiện 2 lần trong 3 từ)
# TF("máy") = 1/3 = 0.33
```

#### **Bước 3: Tính Inverse Document Frequency (IDF)**
```python
# Giả sử có 16 documents, từ "học" xuất hiện trong 10 documents
# IDF("học") = log(16/10) = 0.47
# IDF("máy") = log(16/5) = 1.16  (xuất hiện trong 5 documents)
```

#### **Bước 4: Tính TF-IDF**
```python
# TF-IDF("học") = 0.67 × 0.47 = 0.31
# TF-IDF("máy") = 0.33 × 1.16 = 0.38
```

**Kết quả:** Văn bản được chuyển thành vector `[0.31, 0.38, 0.0, ...]`

---

### **SVM - TÌM ĐƯỜNG PHÂN TÁCH TỐI ƯU**

#### **Bước 1: Hiểu vấn đề**
```python
# Input: Vector TF-IDF của các văn bản training
# Output: Siêu phẳng phân tách các class
# Ví dụ: Class X1 vs X2 vs X3 vs ... vs X16
```

#### **Bước 2: Tìm Support Vectors**
```python
# SVM tìm các điểm "khó phân loại nhất" (support vectors)
# Các điểm này nằm gần ranh giới giữa các class
```

#### **Bước 3: Tính Decision Function**
```python
# Với mỗi văn bản test, SVM tính:
# f(x) = w₁×x₁ + w₂×x₂ + ... + wₙ×xₙ + b
# 
# Nếu f(x) > 0: Class A
# Nếu f(x) < 0: Class B
```

#### **Bước 4: Confidence Score**
```python
# Khoảng cách từ điểm đến siêu phẳng
# Càng xa = càng chắc chắn
svm_scores = svm.decision_function(Xte)  # Khoảng cách
svm_conf = np.abs(svm_scores).max(axis=1)  # Normalize
```

---

### **NAIVE BAYES - TÍNH XÁC SUẤT**

#### **Bước 1: Tính Prior Probability**
```python
# P(Class) = Số documents của class / Tổng số documents
# P(X1) = 1/16 = 0.0625
# P(X2) = 1/16 = 0.0625
# ...
```

#### **Bước 2: Tính Likelihood**
```python
# P(word|class) = (Số lần word xuất hiện trong class + α) / (Tổng từ trong class + α×|vocab|)
# 
# Ví dụ: P("học"|X1) = (5 + 0.5) / (100 + 0.5×1000) = 0.009
# P("máy"|X1) = (2 + 0.5) / (100 + 0.5×1000) = 0.004
```

#### **Bước 3: Tính Posterior Probability**
```python
# P(class|document) = P(class) × ∏P(word|class)
# 
# P(X1|"học máy học") = P(X1) × P("học"|X1) × P("máy"|X1) × P("học"|X1)
#                     = 0.0625 × 0.009 × 0.004 × 0.009
#                     = 2.03e-8
```

#### **Bước 4: Chọn class có xác suất cao nhất**
```python
# So sánh P(X1|doc), P(X2|doc), ..., P(X16|doc)
# Chọn class có xác suất cao nhất
```

---

### **SENTENCETRANSFORMER - HIỂU NGỮ NGHĨA**

#### **Bước 1: Tokenization**
```python
# Input: "học máy học là công nghệ mới"
# Tokens: ["[CLS]", "học", "máy", "học", "là", "công", "nghệ", "mới", "[SEP]"]
```

#### **Bước 2: Embedding**
```python
# Mỗi token được chuyển thành vector 384 chiều
# "học" → [0.1, 0.3, -0.2, 0.5, ...]  # 384 numbers
# "máy" → [0.2, 0.1, 0.4, -0.1, ...]
```

#### **Bước 3: Transformer Processing**
```python
# 12 layers của transformer xử lý:
# Layer 1: Attention mechanism
# Layer 2: Feed-forward network
# ...
# Layer 12: Final representation
```

#### **Bước 4: Pooling**
```python
# Lấy vector đại diện cho toàn bộ câu
# sentence_vector = mean([token1, token2, ..., tokenN])
# Kết quả: [0.15, 0.2, 0.1, 0.3, ...]  # 384 dimensions
```

#### **Bước 5: Centroid Classification**
```python
# Tính centroid cho mỗi class
centroids = {}
for class_id in ["X1", "X2", ..., "X16"]:
    # Lấy tất cả vectors của class này
    class_vectors = embeddings[labels == class_id]
    # Tính trung bình
    centroids[class_id] = np.mean(class_vectors, axis=0)

# Ví dụ:
# centroids["X1"] = [0.1, 0.2, 0.3, ...]  # 384 dimensions
# centroids["X2"] = [0.4, 0.1, 0.5, ...]
```

#### **Bước 6: Cosine Similarity**
```python
# Với mỗi văn bản test:
test_vector = model.encode("công nghệ thông tin")

# Tính similarity với mỗi centroid
similarities = {}
for class_id, centroid in centroids.items():
    # Cosine similarity
    dot_product = np.dot(test_vector, centroid)
    norm_test = np.linalg.norm(test_vector)
    norm_centroid = np.linalg.norm(centroid)
    similarity = dot_product / (norm_test * norm_centroid)
    similarities[class_id] = similarity

# Chọn class có similarity cao nhất
best_class = max(similarities.items(), key=lambda x: x[1])
```

---

## **10. SO SÁNH HIỆU SUẤT CÁC THUẬT TOÁN**

| Thuật toán | Ưu điểm | Nhược điểm | Phù hợp |
|------------|---------|------------|---------|
| **TF-IDF + SVM** | Nhanh, chính xác | Không hiểu ngữ nghĩa | Văn bản ngắn |
| **TF-IDF + CNB** | Đơn giản, robust | Giả định độc lập | Dữ liệu imbalanced |
| **SentenceTransformer** | Hiểu ngữ nghĩa | Chậm, cần GPU | Văn bản dài, phức tạp |

---

## **11. LUỒNG XỬ LÝ CHI TIẾT**

```
📝 Input Text
    ↓
🔄 Parallel Processing:
    ├── Text → TF-IDF → SVM → Prediction + Confidence
    ├── Text → TF-IDF → CNB → Prediction + Confidence  
    └── Text → SentenceTransformer → Centroid → Prediction + Confidence
    ↓
🗳️ Voting Algorithm:
    ├── Count votes for each class
    ├── If majority ≥ 2: Choose majority class
    └── Else: Choose highest confidence
    ↓
📊 Final Output: Class + Confidence Score
```

---

## **12. ĐÁNH GIÁ HIỆU SUẤT**

**Metrics có thể sử dụng:**
- **Accuracy:** Tỷ lệ dự đoán đúng
- **Precision:** TP/(TP+FP) cho mỗi class
- **Recall:** TP/(TP+FN) cho mỗi class
- **F1-Score:** 2×(Precision×Recall)/(Precision+Recall)

**Confidence Score:**
- **SVM:** Normalized decision function
- **CNB:** Maximum probability
- **Embedding:** Cosine similarity

---

## **13. KẾT LUẬN**

**💡 Kết luận:** Hệ thống đã thành công kết hợp 3 thuật toán ML để tạo ra một giải pháp phân loại văn bản robust và chính xác cho tiếng Việt!

**Files quan trọng:**
- `main.py` - Code chính
- `predictions.csv` - Kết quả dự đoán
- `requirements.txt` - Dependencies
- `venv/` - Môi trường ảo Python

**Công nghệ sử dụng:**
- Python 3.11
- scikit-learn
- sentence-transformers
- pandas, numpy
- Ensemble Learning

---

*Tài liệu này được tạo tự động từ cuộc trò chuyện với AI Assistant để hỗ trợ thuyết trình dự án Text Classification.*
