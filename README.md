# 🔍 Text Classification Project

Dự án phân loại văn bản tiếng Việt sử dụng nhiều thuật toán Machine Learning khác nhau.

## 📋 Mô tả

Dự án này thực hiện phân loại văn bản tiếng Việt sử dụng 3 phương pháp chính:
- **SVM + TF-IDF**
- **Naive Bayes + TF-IDF** 
- **SentenceTransformer + Centroid**

Và so sánh với thuật toán **KNN** (K-Nearest Neighbors).

## 🚀 Cài đặt

### Yêu cầu hệ thống
- Python 3.11+
- Windows/Linux/macOS

### Cài đặt dependencies

1. **Clone repository:**
```bash
git clone https://github.com/yourusername/text-classification-project.git
cd text-classification-project
```

2. **Tạo môi trường ảo:**
```bash
python -m venv venv
```

3. **Kích hoạt môi trường ảo:**
```bash
# Windows
venv\Scripts\activate

# Linux/macOS
source venv/bin/activate
```

4. **Cài đặt thư viện:**
```bash
pip install -r requirements.txt
```

## 📁 Cấu trúc dự án

```
text-classification-project/
├── main.py                    # Dự án chính (SVM + Naive Bayes + Embeddings)
├── knn_classifier.py          # Dự án KNN
├── requirements.txt           # Danh sách thư viện
├── .gitignore                # Git ignore file
├── README.md                 # File này
├── THUYET_TRINH_DU_AN.md     # Thuyết trình dự án chính
├── THUYET_TRINH_KNN.md       # Thuyết trình thuật toán KNN
├── train/                    # Dữ liệu training
│   └── train/
│       ├── X1.txt
│       ├── X2.txt
│       └── ...
├── predict.csv               # Dữ liệu test
├── predictions.csv           # Kết quả dự án chính
├── predictions.json          # Kết quả dự án chính (JSON)
├── knn_predictions.csv       # Kết quả KNN
└── knn_predictions.json      # Kết quả KNN (JSON)
```

## 🎯 Sử dụng

### Chạy dự án chính
```bash
python main.py
```

### Chạy dự án KNN
```bash
python knn_classifier.py
```

## 📊 Kết quả

Dự án sẽ tạo ra các file kết quả:
- `predictions.csv` - Kết quả dự án chính
- `predictions.json` - Kết quả dự án chính (JSON)
- `knn_predictions.csv` - Kết quả KNN
- `knn_predictions.json` - Kết quả KNN (JSON)

## 🔧 Thuật toán sử dụng

### Dự án chính
- **TF-IDF + SVM:** Support Vector Machine với TF-IDF
- **TF-IDF + Naive Bayes:** Complement Naive Bayes
- **SentenceTransformer:** Deep learning embeddings
- **Ensemble Voting:** Kết hợp 3 thuật toán

### Dự án KNN
- **KNN-TFIDF:** KNN với TF-IDF vectors
- **KNN-Embeddings:** KNN với SentenceTransformer
- **KNN-Manual:** KNN tự implement
- **Ensemble KNN:** Kết hợp 3 phương pháp KNN

## 📈 Hiệu suất

| Thuật toán | Accuracy | Confidence | Tốc độ |
|------------|----------|------------|--------|
| **SVM + TF-IDF** | - | 0.966 | Nhanh |
| **Naive Bayes** | - | 0.951 | Rất nhanh |
| **SentenceTransformer** | - | 0.800 | Chậm |
| **KNN-TFIDF** | 0.250 | 0.333 | Trung bình |
| **KNN-Embeddings** | 0.312 | 0.333 | Chậm |

## 📚 Tài liệu

- [Thuyết trình dự án chính](THUYET_TRINH_DU_AN.md)
- [Thuyết trình thuật toán KNN](THUYET_TRINH_KNN.md)

## 🤝 Đóng góp

Mọi đóng góp đều được chào đón! Hãy tạo issue hoặc pull request.

## 📄 License

Dự án này được phân phối dưới MIT License.

## 👨‍💻 Tác giả

[Your Name] - [your.email@example.com]

---

*Dự án được tạo để học tập và nghiên cứu về Text Classification với tiếng Việt.*
# KNN_MachineLearning
