# Smart Traffic RL — Gazebo Sim + YOLOv8n + DQN Adaptive Traffic Signal Control

Gazebo Sim (Harmonic) + ROS 2 (Jazzy) 사거리 가상 CCTV 시뮬레이션 환경에서 **YOLOv8n 객체인식**과 **DQN 강화학습**을 연동한 적응형 신호등 제어 프로젝트입니다.  
추후 **TOPST 엣지 보드**에서 추론만 분리 배포할 수 있도록 **시뮬레이션(`sim/`) · 학습(`rl/train.py`) · 추론(`vision/`, `rl/policy_infer.py`, `app/edge_infer.py`)** 모듈이 깔끔하게 분리되어 있습니다.

---

## 디렉토리 구조

```text
smart_traffic_rl/
├── sim/
│   ├── intersection.sdf            # 사거리 도로, 횡단보도/정지선, 중앙 4면 신호등, 가상 CCTV 카메라
│   ├── bridge_config.yaml          # ros_gz_bridge 설정 (/cctv/image_raw, /clock)
│   ├── lane_geometry.py            # 도로·차선 기하학, Fuel 3D 차량 카탈로그, CCTV 카메라 파라미터
│   ├── traffic_light_controller.py # ROS 2 (/traffic_light/cmd -> Gazebo 신호등 시각화 & /traffic_light/state)
│   ├── traffic_manager.py          # Gazebo Fuel 3D 차량 스포너, 비대칭 교통량 생성, 정지선/차간거리 주행 제어
│   └── launch_sim.sh               # 시뮬레이션 스택 일괄 실행 스크립트
├── vision/
│   ├── roi_config.json             # 4방향(N/S/E/W) 다각형 ROI 픽셀 좌표
│   ├── roi_config.py               # ROI 로드/저장/해상도 스케일링
│   ├── detector.py                 # YOLOv8n 차량 탐지 (이미지 전용 입력, 바운딩박스 하단 중심점 -> [N,S,E,W])
│   └── roi_calibrator.py           # OpenCV 마우스 클릭 기반 ROI 인터랙티브 설정 도구
├── rl/
│   ├── signal_fsm.py               # 공용 신호등 FSM (최소 초록 5s, 황색 버퍼 2s) & 6차원 상태 정규화
│   ├── fast_env.py                 # Gymnasium 기반 고속 사거리 환경 (Gazebo와 동일 동역학/인터페이스)
│   ├── train.py                    # Stable-Baselines3 DQN 학습 + Fixed-Timer 비교 + ONNX 자동 export
│   ├── export_onnx.py              # SB3 DQN -> 경량 policy.onnx 변환 및 ORT 수치 일치 검증
│   └── policy_infer.py             # TOPST 이식용 경량 추론 모듈 (OnnxTrafficPolicy: numpy + onnxruntime만 의존)
├── app/
│   ├── dashboard.py                # OpenCV HUD (YOLO 박스, 4방향 ROI, 신호등, 누적 평균 대기차량 그래프, FPS)
│   ├── run_demo.py                 # 실시간 폐루프 데모 (--mode rl|fixed, --backend onnx|sb3)
│   ├── compare_modes.py            # Fixed vs RL 동일 시드 A/B 성능 비교 도구
│   └── edge_infer.py               # TOPST 엣지 보드용 독립 추론 실행기 (ROS 2/Gazebo/PyTorch 의존성 없음)
├── models/                         # yolov8n.pt, dqn_traffic.zip, policy.onnx
└── requirements.txt
```

---

## 핵심 설계 요약

1. **Ground Truth 미사용 원칙 (`vision/detector.py`)**
   - `detector.py`와 `run_demo.py`는 시뮬레이터의 Ground Truth 차량 좌표를 읽지 않고, **오직 `/cctv/image_raw` CCTV RGB 프레임만 입력**받아 COCO 사전학습 `yolov8n.pt`로 `car(2)`, `bus(5)`, `truck(7)`을 탐지합니다.
   - `agnostic_nms=True`로 동일 차량의 중복 클래스 탐지를 방지하고, 바운딩 박스 하단 중심점 `((x1+x2)/2, y2)`이 어느 다각형 ROI(`N, S, E, W`)에 속하는지 계산합니다.
   - Gazebo Fuel의 실제 3D 자동차 메쉬(`Hatchback red`, `Pickup`, `SUV`, `Ambulance`)를 사용하여 사전학습 COCO 모델의 인식률을 확보했습니다.

2. **공정성 기반 차 1대당 평균 대기시간 최소화 MDP (`rl/signal_fsm.py`, `rl/fast_env.py`, `rl/train.py`)**
   - **State (7차원, `[0, 1]` 정규화, CCTV 이미지 전용·GT 미사용):**
     `[N_count/10, S_count/10, E_count/10, W_count/10, current_phase, phase_elapsed_time/45, red_queue_wait_time/25]`
     - `current_phase`: `0` (남북 직진 초록불), `1` (동서 직진 초록불)
     - `red_queue_wait_time`: 빨간불 방향에 대기 차량이 연속 관측된 시간(YOLO 카운트와 시계만으로 추적)
   - **Action (`Discrete(2)`):** `0` (유지), `1` (전환)
   - **제약 조건:** 최소 초록불 유지 `5.0s`, 전환 황색불 버퍼 `2.0s`, **무한 대기 방지 상한(`max_red_wait_time=25.0s`)**
   - **Reward (공정성 + 개별 차량 대기시간 중심):**
     - 개별 대기 차량의 누적 대기시간 $w_i$에 대한 볼록 가중 패널티 $-\sum_i \left(1 + \alpha (w_i / W_{\text{ref}})^2\right)$ (오래 기다리는 차량이 1대라도 있으면 우선 서비스)
     - 방향별 통과 확률 균형 패널티 $-\lambda_{\text{fair}} |r_{\text{NS}} - r_{\text{EW}}|$ (남북·동서 통과율 격차 억제)
     - 무한 대기 상한 강제 전환 패널티 및 불필요한 전환 패널티
   - **모델 선택 기준:** 에피소드 통과 차량 + 잔여 대기 차량 모두를 포함한 **차 1대당 평균 대기시간**, **NS/EW 통과 확률 격차**, **최대 대기시간**을 함께 검증하여 베스트 체크포인트 선정

3. **TOPST 엣지 보드 분리 배포 구조**
   - 엣지 보드에는 `vision/`, `rl/signal_fsm.py`, `rl/policy_infer.py`, `app/dashboard.py`, `app/edge_infer.py`, `models/policy.onnx` (및 선택적 `models/yolov8n.onnx`)만 복사하면 됩니다.
   - `OnnxTrafficPolicy`는 **`numpy` + `onnxruntime`만** 사용하며 PyTorch, SB3, ROS 2, Gazebo 의존성이 전혀 없습니다.

---

## 실행 방법 (WSL2 Ubuntu 24.04 / ROS 2 Jazzy + Gazebo Harmonic)

### 0. 환경 활성화
```bash
source /opt/ros/jazzy/setup.bash
source ~/smart_traffic_venv/bin/activate
cd /mnt/d/traffic_project/smart_traffic_rl
```

### 1. DQN 학습 및 ONNX Export
```bash
python -m rl.train --timesteps 80000 --device cpu
# 개별 ONNX 변환/검증만 실행 시:
python -m rl.export_onnx --sb3-model models/dqn_traffic.zip --output models/policy.onnx
```

### 2. Gazebo 시뮬레이션 스택 실행 (터미널 1)
```bash
# 비대칭 교통량(남북 혼잡, 동서 한산) - GUI 포함
./sim/launch_sim.sh --scenario asymmetric_ns --seed 42

# 헤드리스(서버 렌더링만) 모드 또는 커스텀 방향별 도착률(대/초)
./sim/launch_sim.sh --headless --rates 0.24,0.22,0.05,0.05 --seed 42
```

### 3. 실시간 폐루프 데모 실행 (터미널 2)
```bash
# 강화학습 ONNX 정책 (기본값)
python -m app.run_demo --mode rl --backend onnx

# 고정 타이머(20초 주기) 비교 모드
python -m app.run_demo --mode fixed --fixed-green 20

# 동일 시드 자동 A/B 비교 벤치마크 (Fixed vs RL)
python -m app.compare_modes --run-live --duration 60 --headless
```

### 4. ROI 다각형 수동 캘리브레이션 (선택)
```bash
python -m vision.roi_calibrator --ros-topic /cctv/image_raw
```

### 5. TOPST 엣지 보드 독립 실행 (시뮬레이터/ROS2 없이)
```bash
python -m app.edge_infer --source 0 --yolo-model models/yolov8n.onnx --onnx-policy models/policy.onnx
```

---

## 검증 결과 (실제 측정치)

### 1) FastIntersectionEnv 벤치마크 (5 에피소드 × 300초, Fixed 20s vs DQN ONNX)
| 시나리오 | Fixed 평균 대기 | DQN(ONNX) 평균 대기 | 대기 감소율 | 처리량 (Fixed → DQN) |
|---|---:|---:|---:|---:|
| `balanced` | 5.73 | **3.62** | **-36.7%** | 145.4 → **154.2** |
| `asymmetric_ns` | 5.39 | **3.65** | **-32.4%** | 133.2 → **153.8** |
| `asymmetric_ew` | 5.03 | **2.98** | **-40.8%** | 127.4 → **142.8** |
| `shifting` | 4.99 | **3.14** | **-37.2%** | 131.6 → **150.4** |

### 2) Gazebo Sim + ROS 2 + YOLOv8n 실시간 폐루프 벤치마크 (`asymmetric_ns`, `seed=42`, 75초, 이미지 전용)
| 지표 | Fixed-Timer (20s) | RL-DQN (ONNX) |
|---|---:|---:|
| 평균 대기 차량 수 | 4.313 | **3.114 (-27.8%)** |
| 최대 대기 차량 수 (Peak) | 11 | **7 (-36.4%)** |
| 신호 전환 횟수 | 3 | 4 |
| YOLO 추론 지연 (`imgsz=1280`, GTX 1660) | 30.4 ms | 29.5 ms |
| ONNX 정책 추론 지연 (`policy.onnx`, CPU) | — | **0.096 ms** |
| 전체 폐루프 FPS | 14.5 FPS | **14.8 FPS** |

