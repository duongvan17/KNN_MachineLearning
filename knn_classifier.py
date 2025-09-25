import os, json
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# ======================
# 1. Đọc dữ liệu train
# ======================
print("📚 Đang đọc dữ liệu training...")
train_dir = "train/train"
train_texts, train_labels = [], []

for fname in sorted(os.listdir(train_dir)):
    if fname.endswith(".txt"):
        class_id = os.path.splitext(fname)[0]  # ví dụ X1
        with open(os.path.join(train_dir, fname), encoding="utf-8") as f:
            text = f.read().strip()
        train_texts.append(text)
        train_labels.append(class_id)

train_df = pd.DataFrame({"class_id": train_labels, "text": train_texts})
print(f"✅ Đã đọc {len(train_df)} văn bản training từ {len(train_df.class_id.unique())} classes")

# ======================
# 2. Đọc dữ liệu predict
# ======================
print("📖 Đang đọc dữ liệu predict...")
predict_df = pd.read_csv("predict.csv")  # cột: item_id,text
print(f"✅ Đã đọc {len(predict_df)} văn bản cần dự đoán")

# ======================
# 3. KNN với TF-IDF
# ======================
print("🔍 Đang huấn luyện KNN với TF-IDF...")
vec = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_df=0.9)
Xtr = vec.fit_transform(train_df.text)
ytr = train_df.class_id

# Thử các giá trị K khác nhau
k_values = [3, 5, 7, 9]
best_k = 3
best_accuracy = 0

print("🔧 Đang tìm K tối ưu...")
for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k, metric='cosine')
    knn.fit(Xtr, ytr)
    
    # Cross-validation đơn giản (vì có ít dữ liệu)
    # Sử dụng tất cả training data để fit và test
    predictions = knn.predict(Xtr)
    accuracy = (predictions == ytr).mean()
    print(f"   K={k}: Accuracy = {accuracy:.3f}")
    
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_k = k

print(f"✅ Chọn K = {best_k} với accuracy = {best_accuracy:.3f}")

# Huấn luyện KNN với K tốt nhất
knn_tfidf = KNeighborsClassifier(n_neighbors=best_k, metric='cosine')
knn_tfidf.fit(Xtr, ytr)

# Dự đoán
Xte = vec.transform(predict_df.text.fillna(""))
tfidf_pred = knn_tfidf.predict(Xte)
tfidf_conf = knn_tfidf.predict_proba(Xte).max(axis=1)

print(f"✅ KNN-TFIDF: Dự đoán {len(tfidf_pred)} văn bản")

# ======================
# 4. KNN với Sentence Embeddings
# ======================
print("🧠 Đang huấn luyện KNN với Sentence Embeddings...")
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

# Encode training data
print("   Đang encode training data...")
Xtr_emb = model.encode(train_df.text, convert_to_numpy=True, show_progress_bar=True)

# Encode test data
print("   Đang encode test data...")
Xte_emb = model.encode(predict_df.text.fillna(""), convert_to_numpy=True, show_progress_bar=True)

# Tìm K tối ưu cho embeddings
print("🔧 Đang tìm K tối ưu cho embeddings...")
best_k_emb = 3
best_accuracy_emb = 0

for k in k_values:
    knn_emb = KNeighborsClassifier(n_neighbors=k, metric='cosine')
    knn_emb.fit(Xtr_emb, ytr)
    
    predictions = knn_emb.predict(Xtr_emb)
    accuracy = (predictions == ytr).mean()
    print(f"   K={k}: Accuracy = {accuracy:.3f}")
    
    if accuracy > best_accuracy_emb:
        best_accuracy_emb = accuracy
        best_k_emb = k

print(f"✅ Chọn K = {best_k_emb} với accuracy = {best_accuracy_emb:.3f}")

# Huấn luyện KNN với embeddings
knn_emb = KNeighborsClassifier(n_neighbors=best_k_emb, metric='cosine')
knn_emb.fit(Xtr_emb, ytr)

# Dự đoán
emb_pred = knn_emb.predict(Xte_emb)
emb_conf = knn_emb.predict_proba(Xte_emb).max(axis=1)

print(f"✅ KNN-Embeddings: Dự đoán {len(emb_pred)} văn bản")

# ======================
# 5. KNN Manual với Cosine Similarity
# ======================
print("🔍 Đang thực hiện KNN manual với cosine similarity...")

def knn_manual_cosine(train_embeddings, train_labels, test_embeddings, k=3):
    """
    Thực hiện KNN manual với cosine similarity
    """
    predictions = []
    confidences = []
    
    for test_emb in test_embeddings:
        # Tính cosine similarity với tất cả training embeddings
        similarities = cosine_similarity([test_emb], train_embeddings)[0]
        
        # Tìm K điểm gần nhất
        k_indices = np.argsort(similarities)[-k:]  # K điểm có similarity cao nhất
        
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

# Sử dụng KNN manual
manual_pred, manual_conf = knn_manual_cosine(Xtr_emb, ytr, Xte_emb, k=best_k_emb)
print(f"✅ KNN-Manual: Dự đoán {len(manual_pred)} văn bản")

# ======================
# 6. So sánh kết quả
# ======================
print("\n📊 SO SÁNH KẾT QUẢ CÁC PHƯƠNG PHÁP KNN:")
print("=" * 50)

# Thống kê predictions
methods = {
    "KNN-TFIDF": tfidf_pred,
    "KNN-Embeddings": emb_pred,
    "KNN-Manual": manual_pred
}

for method_name, predictions in methods.items():
    unique_preds = np.unique(predictions, return_counts=True)
    print(f"\n{method_name}:")
    for class_id, count in zip(unique_preds[0], unique_preds[1]):
        print(f"  {class_id}: {count} văn bản")

# So sánh độ tương đồng giữa các phương pháp
print(f"\n🔍 ĐỘ TƯƠNG ĐỒNG GIỮA CÁC PHƯƠNG PHÁP:")
print(f"KNN-TFIDF vs KNN-Embeddings: {(tfidf_pred == emb_pred).mean():.3f}")
print(f"KNN-TFIDF vs KNN-Manual: {(tfidf_pred == manual_pred).mean():.3f}")
print(f"KNN-Embeddings vs KNN-Manual: {(emb_pred == manual_pred).mean():.3f}")

# ======================
# 7. Xuất kết quả
# ======================
print("\n💾 Đang lưu kết quả...")

# Tạo DataFrame kết quả
out = predict_df.copy()
out["knn_tfidf_pred"] = tfidf_pred
out["knn_tfidf_conf"] = tfidf_conf
out["knn_emb_pred"] = emb_pred
out["knn_emb_conf"] = emb_conf
out["knn_manual_pred"] = manual_pred
out["knn_manual_conf"] = manual_conf

# Voting giữa 3 phương pháp KNN
final_preds, final_conf = [], []
for i in range(len(predict_df)):
    votes = [tfidf_pred[i], emb_pred[i], manual_pred[i]]
    counts = pd.Series(votes).value_counts()
    
    if counts.iloc[0] >= 2:  # Có ít nhất 2/3 đồng ý
        final = counts.index[0]
        # Lấy confidence cao nhất trong các phương pháp đồng ý
        confs = [tfidf_conf[i], emb_conf[i], manual_conf[i]]
        conf = max(confs)
    else:
        # Hòa -> chọn phương pháp có confidence cao nhất
        confs = {
            "tfidf": tfidf_conf[i],
            "emb": emb_conf[i], 
            "manual": manual_conf[i]
        }
        best_method = max(confs.items(), key=lambda x: x[1])[0]
        if best_method == "tfidf": final, conf = tfidf_pred[i], tfidf_conf[i]
        elif best_method == "emb": final, conf = emb_pred[i], emb_conf[i]
        else: final, conf = manual_pred[i], manual_conf[i]
    
    final_preds.append(final)
    final_conf.append(conf)

out["final_pred"] = final_preds
out["final_conf"] = final_conf

# Lưu CSV
out.to_csv("knn_predictions.csv", index=False, encoding="utf-8-sig")
print("✅ Đã lưu knn_predictions.csv")

# Lưu JSON
rows = []
for i, row in out.iterrows():
    rows.append(row.to_dict())
with open("knn_predictions.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=2)
print("✅ Đã lưu knn_predictions.json")

# ======================
# 8. Thống kê cuối cùng
# ======================
print("\n📈 THỐNG KÊ CUỐI CÙNG:")
print("=" * 30)
print(f"Tổng số văn bản dự đoán: {len(predict_df)}")
print(f"K tối ưu cho TF-IDF: {best_k}")
print(f"K tối ưu cho Embeddings: {best_k_emb}")
print(f"Accuracy TF-IDF (training): {best_accuracy:.3f}")
print(f"Accuracy Embeddings (training): {best_accuracy_emb:.3f}")

# Thống kê confidence
print(f"\nConfidence trung bình:")
print(f"  KNN-TFIDF: {np.mean(tfidf_conf):.3f}")
print(f"  KNN-Embeddings: {np.mean(emb_conf):.3f}")
print(f"  KNN-Manual: {np.mean(manual_conf):.3f}")
print(f"  Final: {np.mean(final_conf):.3f}")

print("\n🎉 Hoàn thành! Chỉ sử dụng thuật toán KNN để dự đoán.")
