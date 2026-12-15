# Jetson Nano · YOLO26s USB 카메라

이 디렉터리만 Jetson으로 복사한다. 일반 COCO 탐지 모델로 자동차, 오토바이, 버스, 트럭의 사각형과 신뢰도를 표시한다. 추적, CSV, 녹화 기능은 없다. 입력은 고정 512×384, 배치 1이다.

## Jetson에서 처음 한 번

기존 Python 환경의 NumPy와 GUI 지원 OpenCV를 사용한다. 빌드에는 g++, CUDA 10.2 개발 파일, JetPack의 libnvinfer-dev, ONNX 파서와 trtexec가 필요하다. TensorRT Python 바인딩, PyCUDA, Ultralytics는 실행에 필요 없다.

```bash
cd ~/adaptive_traffic_signal/detection
source .venv/bin/activate
cd trt_camera
bash build.sh
python camera.py --source 0 --conf 0.2
```

build.sh는 C++ 연결 라이브러리를 컴파일하고 이 보드에서 trtexec로 FP16 허용 엔진을 만든다. 외부 입력과 출력은 FP32다. 엔진 파일은 다른 장치에서 가져오지 않는다. TensorRT 또는 모델을 바꾸면 다시 빌드한다. 변환 중 오류가 나면 실행을 중단하고 첫 번째 [E] 로그를 확인한다. Nano의 TensorRT 8.0.1에서 빌드와 처리 속도는 아직 검증되지 않았다.

## 다음 실행

VNC 데스크톱의 터미널에서 가상환경을 활성화하고 이 폴더에서 python camera.py를 실행한다. VS Code SSH에서 실행한다면 이 Jetson의 VNC 세션에 맞춰 아래처럼 실행한다.

```bash
DISPLAY=:0 XAUTHORITY=/run/user/1000/gdm/Xauthority python camera.py
```

Road 창에 포커스를 두고 영문 q를 누르면 종료한다. --source 1로 두 번째 장치를 선택할 수 있다. 다른 카메라 프로그램은 먼저 종료한다.

## 모델 재생성 (선택)

road.onnx가 포함되어 있으므로 보드에서 재생성할 필요가 없다. 원본은 Ultralytics YOLO26s 일반 탐지 가중치다. 개발 PC에서 Python 3.12, torch 2.15.0, ultralytics 8.4.0, onnx 1.17.0으로 python export_onnx.py를 실행했다. 기본 end-to-end 모델의 one-to-one 출력을 사용한다. 엔진에 TopK를 넣지 않고 Python에서 후보별 최고 클래스와 신뢰도를 구해 차량 후보를 최대 300개 표시한다. 출력 형식은 [1,4032,84]이며 xyxy 좌표 4개와 COCO 확률 80개다. 일반 Ultralytics 엔진과 출력 규격이 다르다.

모델 출처 및 라이선스는 https://docs.ultralytics.com/models/yolo26/ 및 https://www.ultralytics.com/license 참조.
