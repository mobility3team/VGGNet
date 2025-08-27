import os
import time
import torch
import torchvision
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# === 직접 구현한 PyTorch용 FocalLoss ===
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = torch.tensor(alpha) if alpha is not None else None
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        CE_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-CE_loss)

        if self.alpha is not None:
            if self.alpha.type() != inputs.data.type():
                self.alpha = self.alpha.to(inputs.device)
            at = self.alpha.gather(0, targets)
            loss = at * (1 - pt) ** self.gamma * CE_loss
        else:
            loss = (1 - pt) ** self.gamma * CE_loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss

# === 설정 ===
data_dir = "./dataset"
train_dir = os.path.join(data_dir, "train")
val_dir = os.path.join(data_dir, "val")
save_path = os.path.join(data_dir, "models", "model_vggnet.pth")
batch_size = 16
num_epochs = 10
num_classes = 4

# === GPU 선택 ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] 디바이스 사용 중: {device}")

# === 데이터 증강 및 전처리 ===
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.RandomAffine(10, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# === 데이터셋 및 로더 ===
train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size)

print(f"[INFO] 클래스 목록: {train_dataset.classes}")
print(f"[INFO] 클래스-인덱스 매핑: {train_dataset.class_to_idx}")
class_names = train_dataset.classes  # 예: ['green', 'obstacle', 'red', 'yellow']

# === VGGNet 로드 및 수정 ===
model = models.vgg16(pretrained=True)
for param in model.features.parameters():
    param.requires_grad = False  # feature extractor freeze

model.classifier[6] = nn.Linear(4096, num_classes)
model = model.to(device)

# === 클래스별 alpha 가중치 설정 ===
alpha_map = {
    "obstacle": 0.4,
    "red": 0.2,
    "yellow": 0.2,
    "green": 0.2
}
alpha = [alpha_map[class_name] for class_name in class_names]
print(f"[INFO] 적용된 FocalLoss alpha 값: {alpha}")

# === FocalLoss 적용 ===
criterion = FocalLoss(gamma=2.0, alpha=alpha)
optimizer = optim.Adam(model.classifier[6].parameters(), lr=1e-4)

# === 학습 루프 ===
for epoch in range(num_epochs):
    print(f"\n[Epoch {epoch+1}/{num_epochs}] 시작 ===============================")
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for step, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if (step + 1) % 5 == 0:
            print(f"[훈련] Step {step+1}/{len(train_loader)} | Loss: {loss.item():.4f}")

    train_acc = correct / total
    print(f"[Epoch {epoch+1}] Train Loss: {running_loss:.4f}, Accuracy: {train_acc:.4f}")

    # === 검증 단계 ===
    model.eval()
    correct = 0
    total = 0
    val_loss = 0.0

    with torch.no_grad():
        for step, (images, labels) in enumerate(val_loader):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            val_loss += loss.item()

    val_acc = correct / total
    print(f"[Epoch {epoch+1}] Validation Loss: {val_loss:.4f}, Accuracy: {val_acc:.4f}")

# === 모델 저장 ===
torch.save(model.state_dict(), save_path)
print(f"\n[완료] 모델 저장됨 → {save_path}")

