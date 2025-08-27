import torch
import torchvision.transforms as transforms
import torchvision.models as models
import torch.nn as nn
import torch.nn.functional as F
import cv2
import json
import time
import paho.mqtt.client as mqtt

# === MQTT 설정 ===
broker_address = "localhost"
topic = "v2v/hazard"
mqtt_client = mqtt.Client()
mqtt_client.connect(broker_address, 1883, 60)

# === 클래스-액션 매핑 ===
class_action_map = {
    "obstacle": "stop",
    "red": "stop",
    "yellow": "slowdown",
    "green": "go"
}

# === 클래스 인덱스 (ImageFolder 순서에 맞게) ===
class_names = ["green", "obstacle", "red", "yellow"]

# === 전처리 정의 ===
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# === 모델 불러오기 ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] 현재 사용 중인 디바이스: {device}")
if device.type == 'cuda':
    print(f"[INFO] CUDA 사용 가능: {torch.cuda.get_device_name(0)}")
else:
    print("[INFO] CUDA 사용 불가, CPU로 실행됩니다.")
model = models.vgg16()
model.classifier[6] = nn.Linear(4096, len(class_names))
model.load_state_dict(torch.load("./dataset/models/model_vggnet.pth", map_location=device))
model = model.to(device)
model.eval()

print("[INFO] 모델 로드 완료, 웹캠 시작합니다...")

# === 웹캠 시작 ===
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[ERROR] 웹캠 열기 실패")
    exit()

# === 마지막 전송 클래스/액션 기억 ===
last_class = None
last_action = None

while True:
    ret, frame = cap.read()
    if not ret:
        print("[WARNING] 프레임 읽기 실패")
        continue

    # 전처리 및 예측
    input_tensor = transform(frame).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        prob = F.softmax(output[0], dim=0)
        pred_idx = torch.argmax(prob).item()
        confidence = prob[pred_idx].item()

    class_name = class_names[pred_idx]
    action = class_action_map.get(class_name, "unknown")

    # 동일 class/action 반복이면 건너뛰기
    if class_name == last_class and action == last_action:
        continue
    last_class = class_name
    last_action = action

    # 신뢰도 기준 충족해야 전송
    if confidence >= 0.5:
        msg = {
            "id": "limo_0001",
            "timestamp": int(time.time()),
            "sender": "limo",
            "type": class_name,
            "action": action,
            "confidence": round(confidence, 4),
            "priority": "high"
        }
        mqtt_client.publish(topic, json.dumps(msg))
        print("[전송]", json.dumps(msg, indent=2))

    # 디버깅용 화면 출력
    cv2.putText(frame, f"{class_name} ({confidence:.2f})", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("VGGNet Inference", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 종료 처리
cap.release()
cv2.destroyAllWindows()

