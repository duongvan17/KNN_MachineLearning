import os, json
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# ======================
# 1. Đọc dữ liệu train
# ======================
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

# ======================
# 2. Đọc predict.csv
# ======================
predict_df = pd.read_csv("predict.csv")  # cột: item_id,text

# ======================
# 3. TF-IDF + SVM
# ======================
vec = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_df=0.9)
Xtr = vec.fit_transform(train_df.text)
ytr = train_df.class_id

svm = LinearSVC(C=1.0)
svm.fit(Xtr, ytr)

Xte = vec.transform(predict_df.text.fillna(""))
svm_pred = svm.predict(Xte)
# Sử dụng decision_function để có confidence score
svm_scores = svm.decision_function(Xte)
svm_conf = np.abs(svm_scores).max(axis=1) / (np.abs(svm_scores).max(axis=1).max() + 1e-8)

# ======================
# 4. TF-IDF + ComplementNB
# ======================
cnb = make_pipeline(TfidfVectorizer(ngram_range=(1,2), min_df=2, max_df=0.9),
                    ComplementNB(alpha=0.5))
cnb.fit(train_df.text, train_df.class_id)

cnb_pred = cnb.predict(predict_df.text.fillna(""))
cnb_conf = cnb.predict_proba(predict_df.text.fillna("")).max(axis=1)

# ======================
# 5. SentenceTransformer + centroid
# ======================
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

# encode train -> centroid
Xtr_emb = model.encode(train_df.text, convert_to_numpy=True, show_progress_bar=False)
centroids = {}
for cid in train_df.class_id.unique():
    centroids[cid] = Xtr_emb[train_df.class_id==cid].mean(axis=0)

# encode predict
Xte_emb = model.encode(predict_df.text.fillna(""), convert_to_numpy=True, show_progress_bar=False)

emb_pred, emb_conf = [], []
for v in Xte_emb:
    sims = {cid: cosine_similarity([v],[vec_c])[0,0] for cid, vec_c in centroids.items()}
    cid, score = max(sims.items(), key=lambda kv: kv[1])
    emb_pred.append(cid)
    emb_conf.append(score)

# ======================
# 6. Voting / chọn kết quả cuối
# ======================
final_preds, final_conf = [], []
for i in range(len(predict_df)):
    votes = [svm_pred[i], cnb_pred[i], emb_pred[i]]
    counts = pd.Series(votes).value_counts()
    if counts.iloc[0] >= 2:
        final = counts.index[0]
        conf = max([svm_conf[i], cnb_conf[i], emb_conf[i]])
    else:
        # hòa -> chọn theo confidence cao nhất
        confs = {"svm":svm_conf[i],"cnb":cnb_conf[i],"emb":emb_conf[i]}
        best_model = max(confs.items(), key=lambda kv: kv[1])[0]
        if best_model=="svm": final, conf = svm_pred[i], svm_conf[i]
        if best_model=="cnb": final, conf = cnb_pred[i], cnb_conf[i]
        if best_model=="emb": final, conf = emb_pred[i], emb_conf[i]
    final_preds.append(final)
    final_conf.append(conf)

# ======================
# 7. Xuất kết quả
# ======================
out = predict_df.copy()
out["svm_pred"] = svm_pred
out["cnb_pred"] = cnb_pred
out["emb_pred"] = emb_pred
out["final_pred"] = final_preds
out["confidence"] = final_conf

out.to_csv("predictions.csv", index=False, encoding="utf-8-sig")

rows = []
for i,row in out.iterrows():
    rows.append(row.to_dict())
with open("predictions.json","w",encoding="utf-8") as f:
    json.dump(rows,f,ensure_ascii=False,indent=2)

print("✅ Done! Saved predictions.csv and predictions.json")
