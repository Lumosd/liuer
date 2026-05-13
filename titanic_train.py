import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# =========================
# 1. 读取数据
# =========================

data = pd.read_csv("D:/liaoning/titanic/train.csv")

# =========================
# 2. 数据预处理
# =========================

# 只选部分特征
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']

# 填补缺失值
data['Age'] = data['Age'].fillna(data['Age'].mean())
data['Fare'] = data['Fare'].fillna(data['Fare'].mean())
data['Embarked'] = data['Embarked'].fillna(data['Embarked'].mode()[0])

# 类别编码
label_encoder = LabelEncoder()

data['Sex'] = label_encoder.fit_transform(data['Sex'])
data['Embarked'] = label_encoder.fit_transform(data['Embarked'])

# 输入特征
X = data[features].values

# 标签
y = data['Survived'].values

# 转 tensor
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)

# 划分训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 3. 自定义 Dataset
# =========================

class TitanicDataset(Dataset):

    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# 创建 dataset
train_dataset = TitanicDataset(X_train, y_train)
val_dataset = TitanicDataset(X_val, y_val)

# =========================
# 4. DataLoader
# =========================

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    dataset=val_dataset,
    batch_size=32,
    shuffle=False
)

# =========================
# 5. 构建分类器
# =========================

class TitanicModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(7, 16),
            nn.ReLU(),

            nn.Linear(16, 8),
            nn.ReLU(),

            nn.Linear(8, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

model = TitanicModel()

# =========================
# 6. 损失函数和优化器
# =========================

criterion = nn.BCELoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# =========================
# 7. 开始训练
# =========================

epochs = 100
train_losses = []
val_accuracies = []


def evaluate_accuracy(model, data_loader):
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            outputs = model(batch_x).squeeze()
            predicted = (outputs > 0.5).float()

            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()

    return correct / total

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for batch_x, batch_y in train_loader:

        # 前向传播
        outputs = model(batch_x).squeeze()

        # loss
        loss = criterion(outputs, batch_y)

        # 梯度清零
        optimizer.zero_grad()

        # 反向传播
        loss.backward()

        # 更新参数
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    val_accuracy = evaluate_accuracy(model, val_loader)

    train_losses.append(avg_loss)
    val_accuracies.append(val_accuracy)

    print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}, Val Accuracy: {val_accuracy:.4f}")

# =========================
# 8. 验证准确率
# =========================

model.eval()

correct = 0
total = 0
val_predictions = []
val_true_labels = []

with torch.no_grad():

    for batch_x, batch_y in val_loader:

        outputs = model(batch_x).squeeze()

        predicted = (outputs > 0.5).float()

        val_predictions.extend(predicted.int().tolist())
        val_true_labels.extend(batch_y.int().tolist())

        total += batch_y.size(0)

        correct += (predicted == batch_y).sum().item()

accuracy = correct / total

print(f"Accuracy: {accuracy:.4f}")

# =========================
# 9. 读取 test.csv
# =========================

test_data = pd.read_csv("D:/liaoning/titanic/test.csv")

# 保存 PassengerId
passenger_ids = test_data['PassengerId']

# 缺失值处理
test_data['Age'] = test_data['Age'].fillna(data['Age'].mean())
test_data['Fare'] = test_data['Fare'].fillna(data['Fare'].mean())
test_data['Embarked'] = test_data['Embarked'].fillna(data['Embarked'].mode()[0])

# 类别编码
test_data['Sex'] = label_encoder.fit_transform(test_data['Sex'])
test_data['Embarked'] = label_encoder.fit_transform(test_data['Embarked'])

# 提取特征
X_test = test_data[features].values

# 转 tensor
X_test = torch.tensor(X_test, dtype=torch.float32)

# =========================
# 10. 模型预测
# =========================

model.eval()

with torch.no_grad():

    outputs = model(X_test).squeeze()

    predictions = (outputs > 0.5).int().numpy()
    probabilities = outputs.numpy()

# =========================
# 11. 生成 submission.csv
# =========================

submission = pd.DataFrame({
    'PassengerId': passenger_ids,
    'Survived': predictions
})

submission_path = "submission.csv"

submission.to_csv(
    submission_path,
    index=False
)

# =========================
# 12. Result visualization
# =========================

visualization_path = "titanic_result_visualization.png"

tn = sum((true == 0 and pred == 0) for true, pred in zip(val_true_labels, val_predictions))
fp = sum((true == 0 and pred == 1) for true, pred in zip(val_true_labels, val_predictions))
fn = sum((true == 1 and pred == 0) for true, pred in zip(val_true_labels, val_predictions))
tp = sum((true == 1 and pred == 1) for true, pred in zip(val_true_labels, val_predictions))
confusion_matrix = [[tn, fp], [fn, tp]]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

axes[0, 0].plot(range(1, epochs + 1), train_losses, color="#2563eb")
axes[0, 0].set_title("Training Loss")
axes[0, 0].set_xlabel("Epoch")
axes[0, 0].set_ylabel("Loss")
axes[0, 0].grid(True, alpha=0.3)

axes[0, 1].plot(range(1, epochs + 1), val_accuracies, color="#16a34a")
axes[0, 1].set_title("Validation Accuracy")
axes[0, 1].set_xlabel("Epoch")
axes[0, 1].set_ylabel("Accuracy")
axes[0, 1].set_ylim(0, 1)
axes[0, 1].grid(True, alpha=0.3)

matrix_image = axes[1, 0].imshow(confusion_matrix, cmap="Blues")
axes[1, 0].set_title("Validation Confusion Matrix")
axes[1, 0].set_xlabel("Predicted")
axes[1, 0].set_ylabel("Actual")
axes[1, 0].set_xticks([0, 1], ["Not Survived", "Survived"])
axes[1, 0].set_yticks([0, 1], ["Not Survived", "Survived"])

for row_index, row in enumerate(confusion_matrix):
    for col_index, value in enumerate(row):
        axes[1, 0].text(col_index, row_index, value, ha="center", va="center", color="black")

fig.colorbar(matrix_image, ax=axes[1, 0], fraction=0.046, pad=0.04)

prediction_counts = pd.Series(predictions).value_counts().sort_index()
not_survived_count = prediction_counts.get(0, 0)
survived_count = prediction_counts.get(1, 0)

axes[1, 1].bar(["Not Survived", "Survived"], [not_survived_count, survived_count], color=["#64748b", "#f97316"])
axes[1, 1].set_title("Test Prediction Counts")
axes[1, 1].set_xlabel("Prediction")
axes[1, 1].set_ylabel("Passengers")

for index, value in enumerate([not_survived_count, survived_count]):
    axes[1, 1].text(index, value, str(value), ha="center", va="bottom")

plt.tight_layout()
plt.savefig(visualization_path, dpi=150)
plt.close()

print(f"可视化结果已保存: {visualization_path}")

print("submission.csv 已生成！")
