# YOLO26 OBB 도로 관측

OpenCV 영상 → YOLO26n OBB → ByteTrack → CSV 3종. 신호등 데이터는 수집하지 않는다.
[ObjectCounter 예시](https://www.ultralytics.com/blog/vehicle-counting)의 방향별 통과 개념을 적용해 여러 차선의 유한 선분 통과를 직접 판정한다. 현재 대수는 영역 안의 고유 ID 수다.

## 실행

일반 PC에서는 Python 3.12 가상환경에서 아래처럼 실행한다.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --source road.mp4 --show
python main.py --source 0 --config road.json --device 0
python test_traffic.py
```

--source는 카메라 번호, 로컬 파일, RTSP 주소를 받는다. --show를 빼면 화면 없이 실행한다. q 또는 Esc, 터미널에서는 Ctrl+C로 종료한다. 로컬 파일은 영상 타임스탬프를 우선 사용하며 고정 FPS 영상의 메타데이터가 잘못된 경우 --fps 30 등으로 지정한다. 라이브는 프레임을 읽은 호스트 시간을 쓰므로 스트림 지연과 프레임 누락에 주의한다.

## Jetson Nano

[Jetson 설치 가이드](https://docs.ultralytics.com/guides/nvidia-jetson/)에 따라 보드의 JetPack, Python, CUDA에 맞는 PyTorch와 torchvision을 먼저 준비한다. 원본 Nano의 JetPack 4 기본 Python 환경에서는 최신 Ultralytics 설치를 보장하지 않는다. PC용 패키지로 보드의 GPU 지원 패키지를 덮어쓰지 않는다. 보드에서 아래 결과를 확인한 뒤 --device 0을 쓴다.

```sh
cat /etc/nv_tegra_release
python3 -c "import torch, cv2, ultralytics; print(torch.__version__, torch.cuda.is_available(), cv2.__version__, ultralytics.__version__)"
python3 main.py --source 0 --device 0 --imgsz 640 --model yolo26n-obb.pt
```

[기본 가중치](https://docs.ultralytics.com/tasks/obb/)는 첫 실행 시 다운로드한다. 오프라인이면 --model에 로컬 경로를 지정한다. 처리량과 메모리에 여유가 있으면 --model yolo26s-obb.pt로 비교한다. n/s 모두 보드 실측 전이다. 기본 DOTA 분류는 소형·대형 차량이며 차종과 동일하지 않다. 별도 학습한 OBB 모델은 --classes car,bus,truck 등 모델에 있는 이름만 지정한다. OBB 클래스 ID는 COCO 번호와 다르다.

## 현장 설정

설정 없이 실행하면 ALL로 화면 전체를 집계한다. 진입선이 없으면 vehicle_flow.csv에는 헤더만 기록한다. road.example.json을 road.json으로 복사하고 실제 화면에 맞춰 편집한다. 예시 좌표는 1280×720 가상 도로용이다.

- size는 원본 [너비, 높이]. 좌상단이 (0,0)이고 아래로 y가 증가한다. polygon은 차선 꼭짓점을 순서대로 지정한다. OBB 중심이 처음 포함되는 차선에 할당한다. 영역 밖 차량도 vehicles.csv에 차선 ID 없이 남는다.
- entry와 exit는 각각 [[x1,y1],[x2,y2]] 선분이다. 화면에서 화살표를 바라보고 왼쪽에서 오른쪽으로 건널 때 센다. 수평선을 왼쪽에서 오른쪽으로 그리면 아래로 이동할 때 집계한다. --show로 진입선(녹색), 진출선(빨강), 차선(노랑)을 확인한다. 추적을 시작할 여백을 선 바깥에 둔다.
- 추적 ID별 최초 진입과 진출만 센다. 시작부터 영역 안에 있는 차량은 통과 전까지 유입으로 세지 않는다. ID가 변경되거나 max_gap_s보다 오래 누락되면 경로가 끊길 수 있다. 진입과 진출의 실제 차선이 구분되는 경우 routes에 예를 들어 {"N1->E_out":{"id":"R1","turn":"left"}}를 설정한다. 관측하지 못한 진출은 빈칸이다.
- calibration은 [영상 x(px), 영상 y(px), 도로 X(m), 도로 Y(m)] 형태의 실제 대응점 4개 이상이다. 동일한 노면에 분산된 점을 사용한다. 비우면 위치·속도·가속도·대기시간·실측 크기·점유율을 비워 둔다. 첫 관측의 속도와 첫 두 관측의 가속도도 미정이다.
- 속도는 연속된 추적 위치의 거리/시간, 대기시간은 stop_mps 이하로 stop_s 이상 지속한 구간의 누적값이다. 보정해도 OBB 중심은 접지점과 차이가 있어 실측 검증이 필요하다. 추적 좌표의 흔들림은 특히 가속도에 영향을 준다.
- estimate_footprints를 true로 두면 보정한 OBB 꼭짓점의 최소 외접 사각형 장·단변으로 차량 크기를 추정한다. 차선 점유율은 도로 평면에서 투영 박스 합집합이 차지하는 차선 면적 비율(0~1)이다. 볼록한 차선 영역을 사용한다. 비스듬한 시점에서는 차량 높이로 오차가 커지므로 기본은 꺼져 있다.

## 출력

--output 기본값은 output이며 실행별 하위 폴더를 만든다. 결측값은 빈칸이다.

- vehicles.csv — 프레임별 추적 ID마다 한 행. timestamp는 초, width/height는 px, world_x/y는 m, speed는 m/s, acceleration은 m/s², waiting_time은 초다.
- lane_traffic.csv — 매초와 종료 시 남은 구간에 차선별 한 행. 현재 대수은 관측 차량 기준이며 평균은 유효값만 사용한다. 유입·유출은 직전 구간의 통과 수다. 미설정 선은 빈칸이다.
- vehicle_flow.csv — 진입한 차량마다 진출·추적 만료·정상 종료 시 한 행. spawn_time은 진입을 관측한 시각(s)이다. Gazebo에서 읽기 전에 spawn_time으로 정렬한다. initial_speed는 m/s, 길이와 너비는 m다.
