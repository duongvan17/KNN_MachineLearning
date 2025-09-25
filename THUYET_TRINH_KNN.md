# 🔍 THUYẾT TRÌNH THUẬT TOÁN KNN (K-Nearest Neighbors)

## **1. TỔNG QUAN KNN**

**KNN (K-Nearest Neighbors)** là một thuật toán Machine Learning cổ điển và đơn giản, dựa trên nguyên lý "Hãy hỏi hàng xóm của bạn!"

**Đặc điểm chính:**
- **Lazy Learning:** Không cần "học" trước, chỉ dự đoán khi có dữ liệu mới
- **Instance-based:** Dựa trên các instance (mẫu) đã có
- **Non-parametric:** Không giả định về phân phối dữ liệu

---

## **2. NGUYÊN LÝ HOẠT ĐỘNG**

### **🎯 Ý tưởng cơ bản:**
> "Những điểm gần nhau thường thuộc cùng một class"

### **📊 Quy trình:**
1. **Tính khoảng cách** từ điểm test đến tất cả điểm training
2. **Tìm K điểm gần nhất** (K neighbors)
3. **Vote theo class** của K điểm gần nhất
4. **Chọn class có nhiều vote nhất**

---

## **3. CÁC LOẠI KHOẢNG CÁCH**

### **📏 Euclidean Distance (Khoảng cách Euclid)**
```python
# Cho 2 điểm A(x1, y1) và B(x2, y2)
distance = sqrt((x2-x1)² + (y2-y1)²)

# Cho vector n chiều:
distance = sqrt(Σ(xi - yi)²)
```

**Ưu điểm:** Đơn giản, trực quan
**Nhược điểm:** Nhạy cảm với scale của features

### **📏 Manhattan Distance (Khoảng cách Manhattan)**
```python
# Tổng các khoảng cách tuyệt đối
distance = Σ|xi - yi|
```

**Ưu điểm:** Robust với outliers
**Nhược điểm:** Không phù hợp với high-dimensional data

### **📏 Cosine Distance**
```python
# Dựa trên góc giữa 2 vector
distance = 1 - cosine_similarity(A, B)
cosine_similarity = (A · B) / (||A|| × ||B||)
```

**Ưu điểm:** Tốt với text data, không bị ảnh hưởng bởi magnitude
**Nhược điểm:** Chỉ quan tâm đến hướng, không quan tâm đến độ lớn

---

## **4. VÍ DỤ THỰC TẾ**

### **🎯 Ví dụ 2D đơn giản:**
```python
# Training data
training_points = [
    ([1, 1], "A"),
    ([1, 2], "A"), 
    ([2, 1], "A"),
    ([5, 5], "B"),
    ([6, 5], "B"),
    ([5, 6], "B")
]

# Test point
test_point = [3, 3]

# K = 3
# Tính khoảng cách Euclidean:
# ([1,1], "A"): sqrt((3-1)² + (3-1)²) = sqrt(8) = 2.83
# ([1,2], "A"): sqrt((3-1)² + (3-2)²) = sqrt(5) = 2.24
# ([2,1], "A"): sqrt((3-2)² + (3-1)²) = sqrt(5) = 2.24
# ([5,5], "B"): sqrt((3-5)² + (3-5)²) = sqrt(8) = 2.83
# ([6,5], "B"): sqrt((3-6)² + (3-5)²) = sqrt(13) = 3.61
# ([5,6], "B"): sqrt((3-5)² + (3-6)²) = sqrt(13) = 3.61

# K=3 điểm gần nhất:
# 1. ([1,2], "A") - 2.24
# 2. ([2,1], "A") - 2.24  
# 3. ([1,1], "A") - 2.83

# Voting: A=3, B=0
# → Kết quả: Class A
```

---

## **5. KNN CHO TEXT CLASSIFICATION**

### **🔍 Với TF-IDF vectors:**
```python
# 1. Chuyển văn bản thành TF-IDF vector
text_vector = tfidf_vectorizer.transform(["học máy học"])

# 2. Tính cosine distance đến tất cả training vectors
distances = cosine_distances(text_vector, training_vectors)

# 3. Tìm K điểm gần nhất
k_nearest_indices = np.argsort(distances[0])[:K]

# 4. Vote theo class
votes = {}
for idx in k_nearest_indices:
    class_label = training_labels[idx]
    votes[class_label] = votes.get(class_label, 0) + 1

# 5. Chọn class có nhiều vote nhất
predicted_class = max(votes.items(), key=lambda x: x[1])[0]
```

### **🧠 Với Sentence Embeddings:**
```python
# 1. Encode văn bản thành embedding
text_embedding = sentence_transformer.encode(["học máy học"])

# 2. Tính cosine similarity với training embeddings
similarities = cosine_similarity(text_embedding, training_embeddings)[0]

# 3. Tìm K điểm có similarity cao nhất
k_nearest_indices = np.argsort(similarities)[-K:]

# 4. Vote theo class
votes = {}
for idx in k_nearest_indices:
    class_label = training_labels[idx]
    votes[class_label] = votes.get(class_label, 0) + 1

# 5. Chọn class có nhiều vote nhất
predicted_class = max(votes.items(), key=lambda x: x[1])[0]
```

---

## **6. CÁCH CHỌN K TỐI ƯU**

### **❌ K quá nhỏ (K=1):**
- **Ưu điểm:** Phân biệt tốt các class
- **Nhược điểm:** Nhạy cảm với noise, dễ overfitting
- **Ví dụ:** Một điểm nhiễu có thể làm sai kết quả

### **❌ K quá lớn:**
- **Ưu điểm:** Giảm noise, ổn định
- **Nhược điểm:** Mất chi tiết, có thể underfitting
- **Ví dụ:** K = N (tất cả điểm) → luôn chọn class đa số

### **✅ K tối ưu:**
- **Quy tắc chung:** K = √n (n = số điểm training)
- **Cross-validation:** Thử nhiều giá trị K, chọn K có accuracy cao nhất
- **K lẻ:** Để tránh hòa khi voting
- **Ví dụ:** Với 100 điểm training → K = 10

---

## **7. IMPLEMENTATION TRONG DỰ ÁN**

### **🔧 Code KNN với scikit-learn:**
```python
from sklearn.neighbors import KNeighborsClassifier

# KNN với TF-IDF
knn_tfidf = KNeighborsClassifier(n_neighbors=3, metric='cosine')
knn_tfidf.fit(Xtr_tfidf, ytr)
predictions = knn_tfidf.predict(Xte_tfidf)
confidences = knn_tfidf.predict_proba(Xte_tfidf).max(axis=1)

# KNN với Embeddings
knn_emb = KNeighborsClassifier(n_neighbors=3, metric='cosine')
knn_emb.fit(Xtr_emb, ytr)
predictions = knn_emb.predict(Xte_emb)
confidences = knn_emb.predict_proba(Xte_emb).max(axis=1)
```

### **🔧 KNN Manual Implementation:**
```python
def knn_manual_cosine(train_embeddings, train_labels, test_embeddings, k=3):
    predictions = []
    confidences = []
    
    for test_emb in test_embeddings:
        # Tính cosine similarity với tất cả training embeddings
        similarities = cosine_similarity([test_emb], train_embeddings)[0]
        
        # Tìm K điểm gần nhất
        k_indices = np.argsort(similarities)[-k:]
        
        # Vote theo class
        votes = {}
        for idx in k_indices:
            class_label = train_labels[idx]
            votes[class_label] = votes.get(class_label, 0) + 1
        
        # Chọn class có nhiều vote nhất
        predicted_class = max(votes.items(), key=lambda x: x[1])[0]
        
        # Confidence = similarity trung bình của K điểm gần nhất
        confidence = np.mean([similarities[idx] for idx in k_indices])
        
        predictions.append(predicted_class)
        confidences.append(confidence)
    
    return predictions, confidences
```

---

## **8. KẾT QUẢ THỰC NGHIỆM**

### **📊 So sánh 3 phương pháp KNN:**

| Phương pháp | Accuracy (training) | Confidence | Phân bố classes |
|-------------|-------------------|------------|-----------------|
| **KNN-TFIDF** | 0.250 | 0.333 | 12 classes |
| **KNN-Embeddings** | 0.312 | 0.333 | 12 classes |
| **KNN-Manual** | - | 0.575 | 13 classes |

### **🔍 Độ tương đồng giữa các phương pháp:**
- **KNN-TFIDF vs KNN-Embeddings:** 24.2%
- **KNN-TFIDF vs KNN-Manual:** 7.4%
- **KNN-Embeddings vs KNN-Manual:** 34.7%

**→ Các phương pháp KNN cho kết quả khác nhau đáng kể!**

---

## **9. ƯU NHƯỢC ĐIỂM KNN**

### **✅ Ưu điểm:**
- **Đơn giản:** Dễ hiểu và implement
- **Không cần training:** Lazy learning
- **Linh hoạt:** Hoạt động tốt với nhiều loại dữ liệu
- **Không giả định:** Không cần giả định về phân phối dữ liệu
- **Robust với noise:** Nếu K > 1

### **❌ Nhược điểm:**
- **Chậm:** Phải tính khoảng cách đến tất cả điểm training
- **Nhạy cảm với chiều cao:** Curse of dimensionality
- **Nhạy cảm với noise:** Nếu K = 1
- **Cần chuẩn hóa:** Các feature phải có cùng scale
- **Memory intensive:** Phải lưu toàn bộ training data

---

## **10. KNN VS CÁC THUẬT TOÁN KHÁC**

| Thuật toán | Tốc độ | Độ chính xác | Dễ hiểu | Xử lý noise | Memory |
|------------|--------|--------------|---------|-------------|--------|
| **KNN** | Chậm | Trung bình | Rất cao | Tốt (K>1) | Cao |
| **SVM** | Nhanh | Cao | Trung bình | Tốt | Thấp |
| **Naive Bayes** | Rất nhanh | Trung bình | Cao | Tốt | Thấp |
| **Neural Networks** | Chậm | Rất cao | Thấp | Rất tốt | Trung bình |

---

## **11. TẠI SAO KNN KHÔNG HIỆU QUẢ TRONG DỰ ÁN NÀY?**

### **❌ Vấn đề chính:**
1. **Dữ liệu ít:** Chỉ có 16 samples training
2. **Mỗi class 1 sample:** Không đủ để học pattern
3. **High-dimensional:** TF-IDF có hàng nghìn chiều
4. **Curse of dimensionality:** KNN kém hiệu quả với chiều cao

### **📊 Ví dụ minh họa:**
```python
# Với 16 samples và 1000+ chiều:
# - Khoảng cách giữa các điểm gần như bằng nhau
# - Không có pattern rõ ràng
# - KNN không thể phân biệt được
```

### **🔍 Curse of Dimensionality:**
- **Vấn đề:** Khi số chiều tăng, khoảng cách giữa các điểm gần như bằng nhau
- **Giải pháp:** Dimensionality reduction (PCA, t-SNE)
- **Thay thế:** Sử dụng thuật toán khác phù hợp hơn

---

## **12. KHI NÀO NÊN SỬ DỤNG KNN?**

### **✅ Phù hợp khi:**
- **Dữ liệu ít chiều:** 2D, 3D, hoặc ít hơn 10 chiều
- **Dữ liệu đủ:** Ít nhất vài trăm samples
- **Cần giải thích:** Kết quả dễ hiểu
- **Prototype nhanh:** Muốn thử nghiệm nhanh

### **❌ Không phù hợp khi:**
- **Dữ liệu nhiều chiều:** > 50 chiều
- **Dữ liệu ít:** < 100 samples
- **Cần tốc độ:** Real-time prediction
- **Memory hạn chế:** Không thể lưu toàn bộ training data

---

## **13. ENSEMBLE KNN**

### **🔧 Kết hợp nhiều phương pháp KNN:**
```python
# 1. KNN với TF-IDF
knn_tfidf = KNeighborsClassifier(n_neighbors=3, metric='cosine')
knn_tfidf.fit(Xtr_tfidf, ytr)
pred_tfidf = knn_tfidf.predict(Xte_tfidf)

# 2. KNN với Embeddings
knn_emb = KNeighborsClassifier(n_neighbors=3, metric='cosine')
knn_emb.fit(Xtr_emb, ytr)
pred_emb = knn_emb.predict(Xte_emb)

# 3. KNN Manual
pred_manual, _ = knn_manual_cosine(Xtr_emb, ytr, Xte_emb, k=3)

# 4. Voting
final_predictions = []
for i in range(len(Xte)):
    votes = [pred_tfidf[i], pred_emb[i], pred_manual[i]]
    counts = pd.Series(votes).value_counts()
    final_pred = counts.index[0]  # Majority vote
    final_predictions.append(final_pred)
```

### **✅ Ưu điểm Ensemble KNN:**
- **Giảm bias:** Kết hợp nhiều phương pháp
- **Tăng accuracy:** Nếu các phương pháp bổ sung nhau
- **Robust:** Ít bị ảnh hưởng bởi noise

---

## **14. KẾT LUẬN**

### **💡 KNN là gì:**
- **Thuật toán đơn giản** dựa trên khoảng cách
- **Lazy learning** - không cần training
- **Instance-based** - dựa trên các mẫu đã có

### **🎯 Khi nào dùng KNN:**
- **Dữ liệu ít chiều** và đủ lớn
- **Cần giải thích** kết quả
- **Prototype nhanh**

### **⚠️ Hạn chế:**
- **Chậm** với dữ liệu lớn
- **Kém hiệu quả** với high-dimensional data
- **Cần memory** để lưu training data

### **🚀 Trong dự án này:**
- KNN **không phù hợp** vì dữ liệu ít và nhiều chiều
- **Ensemble learning** (SVM + Naive Bayes + Embeddings) hiệu quả hơn
- KNN chỉ phù hợp để **học tập và so sánh**

---

## **15. 🔍 PHÂN TÍCH CHI TIẾT THUẬT TOÁN KNN**

### **🎯 TỔNG QUAN QUY TRÌNH**

```
📚 Dữ liệu training (16 văn bản) → 3 phương pháp KNN → 🗳️ Voting → 📊 Kết quả cuối
```

---

### **🔍 PHƯƠNG PHÁP 1: KNN-TFIDF**

#### **Bước 1: Chuyển đổi văn bản thành số**
```python
# Ví dụ văn bản: "học máy học là công nghệ mới"
# TF-IDF Vector: [0.31, 0.38, 0.0, 0.15, 0.42, 0.28, 0.33, ...]
# Mỗi văn bản → 1 vector có hàng nghìn chiều
```

#### **Bước 2: Tìm K điểm gần nhất**
```python
# Với mỗi văn bản test:
# 1. Tính cosine distance đến tất cả 16 văn bản training
# 2. Sắp xếp theo khoảng cách (từ gần đến xa)
# 3. Lấy K=3 điểm gần nhất
```

#### **Bước 3: Voting**
```python
# Ví dụ K=3 điểm gần nhất:
# - Văn bản 1: class X1, distance=0.2
# - Văn bản 2: class X1, distance=0.3  
# - Văn bản 3: class X2, distance=0.4
# 
# Votes: X1=2, X2=1
# → Kết quả: X1 (đa số)
```

#### **Bước 4: Confidence Score**
```python
# Confidence = xác suất của class được chọn
# P(X1) = 2/3 = 0.67
```

---

### **🧠 PHƯƠNG PHÁP 2: KNN-EMBEDDINGS**

#### **Bước 1: Encode văn bản thành embeddings**
```python
# Văn bản: "học máy học là công nghệ mới"
# SentenceTransformer → [0.15, 0.2, 0.1, 0.3, ...] (384 chiều)
# Vector này "hiểu" ngữ nghĩa của văn bản
```

#### **Bước 2: Tìm K điểm gần nhất trong không gian ngữ nghĩa**
```python
# Tính cosine similarity giữa test embedding và 16 training embeddings
# Tìm 3 embeddings gần nhất về mặt ngữ nghĩa
```

#### **Bước 3: Voting theo ngữ nghĩa**
```python
# Ví dụ:
# - Embedding 1: class X1, similarity=0.85 (rất giống)
# - Embedding 2: class X1, similarity=0.82 (rất giống)
# - Embedding 3: class X2, similarity=0.78 (giống)
# 
# Votes: X1=2, X2=1
# → Kết quả: X1 (dựa trên ngữ nghĩa)
```

---

### **🔧 PHƯƠNG PHÁP 3: KNN-MANUAL**

#### **Bước 1: Tự implement KNN**
```python
def knn_manual_cosine(train_embeddings, train_labels, test_embeddings, k=3):
    # Không dùng sklearn, tự tính toán
```

#### **Bước 2: Tính cosine similarity thủ công**
```python
# Với mỗi test embedding:
similarities = cosine_similarity([test_emb], train_embeddings)[0]
# Kết quả: [0.85, 0.82, 0.78, 0.65, ...] (16 similarities)
```

#### **Bước 3: Tìm K điểm gần nhất**
```python
k_indices = np.argsort(similarities)[-k:]  # 3 indices có similarity cao nhất
# Ví dụ: [5, 2, 8] (indices của 3 điểm gần nhất)
```

#### **Bước 4: Voting và confidence**
```python
votes = {}
for idx in k_indices:
    class_label = train_labels[idx]
    votes[class_label] = votes.get(class_label, 0) + 1

# Confidence = similarity trung bình của K điểm
confidence = np.mean([similarities[idx] for idx in k_indices])
```

---

### **🗳️ ENSEMBLE VOTING**

#### **Bước 1: Thu thập 3 predictions**
```python
# Ví dụ cho 1 văn bản test:
tfidf_pred = "X1"
emb_pred = "X1" 
manual_pred = "X2"
```

#### **Bước 2: Đếm votes**
```python
votes = ["X1", "X1", "X2"]
counts = pd.Series(votes).value_counts()
# X1: 2 votes
# X2: 1 vote
```

#### **Bước 3: Quyết định**
```python
if counts.iloc[0] >= 2:  # Có đa số (2/3)
    final_pred = "X1"  # Chọn đa số
    conf = max([tfidf_conf, emb_conf, manual_conf])  # Confidence cao nhất
else:
    # Hòa → chọn confidence cao nhất
    confs = {"tfidf": 0.33, "emb": 0.33, "manual": 0.57}
    best_method = "manual"  # Confidence cao nhất
    final_pred = "X2"  # Kết quả của manual
```

---

### **📊 VÍ DỤ THỰC TẾ TỪ KẾT QUẢ**

**Ví dụ phân tích kết quả:**

```json
{
  "item_id": "1.1_co_ban",
  "text": "Bậc 1 (ở trình độ cơ bản và có hướng dẫn)...",
  "knn_tfidf_pred": "X14",      // KNN-TFIDF: X14
  "knn_tfidf_conf": 0.333,      // Confidence thấp
  "knn_emb_pred": "X14",        // KNN-Embeddings: X14  
  "knn_emb_conf": 0.333,        // Confidence thấp
  "knn_manual_pred": "X7",      // KNN-Manual: X7
  "knn_manual_conf": 0.626,     // Confidence cao
  "final_pred": "X14",          // Kết quả cuối: X14 (2/3 đồng ý)
  "final_conf": 0.626           // Lấy confidence cao nhất (từ manual)
}
```

**Giải thích:**
- **KNN-TFIDF + KNN-Embeddings đồng ý:** X14 (2 votes)
- **KNN-Manual khác:** X7 (1 vote)
- **Quyết định:** Chọn X14 vì có đa số (2/3)
- **Confidence:** 0.626 (lấy từ manual vì cao nhất)

---

### **🔍 TẠI SAO CÁC PHƯƠNG PHÁP CHO KẾT QUẢ KHÁC NHAU?**

#### **🔹 KNN-TFIDF:**
- **Dựa trên:** Từ khóa, cấu trúc câu
- **Ưu điểm:** Nhanh, đơn giản
- **Nhược điểm:** Không hiểu ngữ nghĩa

#### **🔹 KNN-Embeddings:**
- **Dựa trên:** Ngữ nghĩa, ngữ cảnh
- **Ưu điểm:** Hiểu ý nghĩa văn bản
- **Nhược điểm:** Có thể bị ảnh hưởng bởi model

#### **🔧 KNN-Manual:**
- **Dựa trên:** Cosine similarity thủ công
- **Ưu điểm:** Kiểm soát hoàn toàn
- **Nhược điểm:** Có thể có lỗi implementation

---

### **📈 TẠI SAO KNN KHÔNG HIỆU QUẢ?**

#### **❌ Vấn đề chính:**
1. **Dữ liệu ít:** Chỉ có 16 samples training
2. **Mỗi class 1 sample:** Không đủ để học pattern
3. **High-dimensional:** TF-IDF có hàng nghìn chiều
4. **Curse of dimensionality:** KNN kém hiệu quả với chiều cao

#### **📊 Ví dụ minh họa:**
```python
# Với 16 samples và 1000+ chiều:
# - Khoảng cách giữa các điểm gần như bằng nhau
# - Không có pattern rõ ràng
# - KNN không thể phân biệt được
```

---

### **🎯 KẾT LUẬN**

**Thuật toán KNN đã làm:**
1. **Chuyển đổi văn bản thành số** (TF-IDF + Embeddings)
2. **Tìm K điểm gần nhất** trong không gian vector
3. **Vote theo class** của K điểm gần nhất
4. **Kết hợp 3 phương pháp** để tăng độ chính xác
5. **Tính confidence score** cho mỗi prediction

**Kết quả:** Mặc dù KNN đơn giản và dễ hiểu, nhưng không phù hợp với dữ liệu ít và chiều cao như trong trường hợp này. Ensemble learning (SVM + Naive Bayes + Embeddings) trong dự án gốc hiệu quả hơn nhiều! 🚀

---

## **16. NGUYÊN LÝ HOẠT ĐỘNG CHI TIẾT CÁC THUẬT TOÁN**

### **🔍 KNN-TFIDF**

#### **Nguyên lý hoạt động:**
1. **Vectorization:** Chuyển văn bản thành vector TF-IDF
2. **Distance Calculation:** Tính cosine distance giữa test vector và tất cả training vectors
3. **Neighbor Selection:** Tìm K điểm có khoảng cách nhỏ nhất
4. **Voting:** Đếm số lượng class trong K điểm gần nhất
5. **Classification:** Chọn class có nhiều vote nhất

#### **Loại khoảng cách sử dụng:**
- **Cosine Distance:** `1 - cosine_similarity(A, B)`
- **Lý do chọn:** Tốt với text data, không bị ảnh hưởng bởi độ dài văn bản
- **Công thức:** `cosine_similarity = (A · B) / (||A|| × ||B||)`

#### **Ưu điểm:**
- Nhanh và đơn giản
- Không cần training model phức tạp
- Hoạt động tốt với từ khóa

#### **Nhược điểm:**
- Không hiểu ngữ nghĩa
- Nhạy cảm với từ đồng nghĩa
- Không xử lý được ngữ cảnh

---

### **🧠 KNN-EMBEDDINGS**

#### **Nguyên lý hoạt động:**
1. **Encoding:** Sử dụng SentenceTransformer để encode văn bản thành vector 384 chiều
2. **Semantic Similarity:** Tính cosine similarity trong không gian ngữ nghĩa
3. **Neighbor Selection:** Tìm K embeddings có similarity cao nhất
4. **Voting:** Đếm class của K embeddings gần nhất
5. **Classification:** Chọn class có nhiều vote nhất

#### **Loại khoảng cách sử dụng:**
- **Cosine Similarity:** `(A · B) / (||A|| × ||B||)`
- **Lý do chọn:** Phù hợp với high-dimensional embeddings
- **Đặc điểm:** Quan tâm đến hướng vector, không quan tâm đến độ lớn

#### **Ưu điểm:**
- Hiểu ngữ nghĩa văn bản
- Xử lý được từ đồng nghĩa
- Robust với cấu trúc câu khác nhau

#### **Nhược điểm:**
- Chậm hơn TF-IDF
- Cần model pre-trained
- Có thể bị ảnh hưởng bởi bias của model

---

### **🔧 KNN-MANUAL**

#### **Nguyên lý hoạt động:**
1. **Manual Implementation:** Tự code KNN không dùng sklearn
2. **Similarity Calculation:** Tính cosine similarity thủ công
3. **Sorting:** Sắp xếp similarities theo thứ tự giảm dần
4. **Top-K Selection:** Lấy K điểm có similarity cao nhất
5. **Weighted Voting:** Có thể áp dụng trọng số dựa trên similarity

#### **Loại khoảng cách sử dụng:**
- **Cosine Similarity:** Tự implement
- **Công thức:** `similarity = dot_product / (norm_A * norm_B)`
- **Normalization:** Vector được normalize trước khi tính similarity

#### **Ưu điểm:**
- Kiểm soát hoàn toàn thuật toán
- Có thể tùy chỉnh logic voting
- Hiểu rõ từng bước xử lý

#### **Nhược điểm:**
- Có thể có lỗi implementation
- Chậm hơn so với sklearn
- Khó debug khi có vấn đề

---

### **📊 SO SÁNH CÁC PHƯƠNG PHÁP**

| Phương pháp | Khoảng cách | Tốc độ | Độ chính xác | Ngữ nghĩa | Kiểm soát |
|-------------|-------------|--------|--------------|-----------|-----------|
| **KNN-TFIDF** | Cosine Distance | Nhanh | Trung bình | Không | Thấp |
| **KNN-Embeddings** | Cosine Similarity | Chậm | Cao | Có | Trung bình |
| **KNN-Manual** | Cosine Similarity | Chậm | Trung bình | Có | Cao |

---

### **🔍 CHI TIẾT COSINE SIMILARITY**

#### **Công thức toán học:**
```
cosine_similarity(A, B) = (A · B) / (||A|| × ||B||)

Trong đó:
- A · B = dot product của 2 vector
- ||A|| = norm (độ dài) của vector A
- ||B|| = norm (độ dài) của vector B
```

#### **Tại sao dùng Cosine Similarity:**
1. **Scale-invariant:** Không bị ảnh hưởng bởi độ dài văn bản
2. **Direction-focused:** Quan tâm đến hướng vector (ngữ nghĩa)
3. **Range:** Giá trị từ -1 đến 1, dễ interpret
4. **Efficient:** Tính toán nhanh với high-dimensional data

#### **Ví dụ tính toán:**
```python
# Vector A: [1, 2, 3]
# Vector B: [2, 4, 6]

# Dot product: 1*2 + 2*4 + 3*6 = 2 + 8 + 18 = 28
# Norm A: sqrt(1² + 2² + 3²) = sqrt(14) ≈ 3.74
# Norm B: sqrt(2² + 4² + 6²) = sqrt(56) ≈ 7.48

# Cosine similarity: 28 / (3.74 × 7.48) ≈ 0.999
# → Hai vector gần như cùng hướng (rất giống nhau)
```

---

### **⚡ TỐI ƯU HÓA THUẬT TOÁN**

#### **1. Preprocessing:**
```python
# Normalize vectors để tăng tốc tính cosine similarity
def normalize_vectors(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / norms
```

#### **2. Vectorized Operations:**
```python
# Sử dụng numpy để tính toán nhanh
def cosine_similarity_batch(test_vector, training_vectors):
    # test_vector: (1, d)
    # training_vectors: (n, d)
    similarities = np.dot(test_vector, training_vectors.T)
    return similarities[0]  # (n,)
```

#### **3. Memory Optimization:**
```python
# Chỉ lưu K điểm gần nhất thay vì tất cả
def knn_optimized(test_vector, training_vectors, k=3):
    similarities = cosine_similarity_batch(test_vector, training_vectors)
    top_k_indices = np.argsort(similarities)[-k:]
    return top_k_indices, similarities[top_k_indices]
```

---

### **🎯 KHI NÀO DÙNG PHƯƠNG PHÁP NÀO?**

#### **Dùng KNN-TFIDF khi:**
- Cần tốc độ cao
- Dữ liệu có từ khóa rõ ràng
- Không cần hiểu ngữ nghĩa sâu
- Prototype nhanh

#### **Dùng KNN-Embeddings khi:**
- Cần hiểu ngữ nghĩa
- Văn bản phức tạp, dài
- Có từ đồng nghĩa nhiều
- Accuracy quan trọng hơn tốc độ

#### **Dùng KNN-Manual khi:**
- Cần tùy chỉnh thuật toán
- Muốn hiểu rõ cách hoạt động
- Có yêu cầu đặc biệt về voting
- Research và experimentation

---

## **17. FILES LIÊN QUAN**

- `knn_classifier.py` - Code implementation KNN
- `knn_predictions.csv` - Kết quả dự đoán KNN
- `knn_predictions.json` - Kết quả dự đoán KNN (JSON)
- `THUYET_TRINH_DU_AN.md` - Thuyết trình dự án chính

---

*Tài liệu này được tạo để hỗ trợ thuyết trình về thuật toán KNN trong dự án Text Classification.*
