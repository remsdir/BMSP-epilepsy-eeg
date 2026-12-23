import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

# 下载原版数据集
path = kagglehub.dataset_download("harunshimanto/epileptic-seizure-recognition")
csv_path = path + "/Epileptic Seizure Recognition.csv"
df = pd.read_csv(csv_path)

df = df.drop(df.columns[0], axis=1)

# 二分类：y == 1 是癫痫发作，其余为 0
df["y"] = df["y"].astype(int)
df["y"] = df["y"].apply(lambda x: 1 if x == 1 else 0)

X = df.drop("y", axis=1)
y = df["y"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = SVC()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("准确率：", accuracy_score(y_test, y_pred))
print("\n混淆矩阵：")
print(confusion_matrix(y_test, y_pred))
print("\n分类报告：")
print(classification_report(y_test, y_pred))

plt.figure(figsize=(5, 4))
cm = confusion_matrix(y_test, y_pred)
plt.imshow(cm, cmap="Blues")
plt.colorbar()
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.show()
