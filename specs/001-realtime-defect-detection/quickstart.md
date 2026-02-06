# Quickstart: Real-time Defect Detection System

**Feature**: 001-realtime-defect-detection
**Date**: 2026-02-04

## Prerequisites

### System Requirements
- Windows 10/11
- NVIDIA GPU with CUDA support
- NVIDIA Driver 525.0+
- Python 3.11+

### Hardware
- USB 웹캠 또는 IP 카메라 (RTSP 지원)
- 최소 720p (1280x720) 해상도 지원

---

## Installation

### 1. CUDA Toolkit 설치

NVIDIA CUDA Toolkit 12.x 설치:
```
https://developer.nvidia.com/cuda-downloads
```

설치 확인:
```bash
nvidia-smi
```

### 2. Python 환경 설정

```bash
# 가상환경 생성
python -m venv venv

# 활성화
venv\Scripts\activate

# 의존성 설치
pip install -r requirements.txt
```

### 3. 모델 파일 배치

`best.pt` 파일을 프로젝트 루트에 복사:
```
testproject/
├── best.pt          <-- 여기에 배치
├── src/
└── ...
```

---

## Configuration

### config.json (자동 생성됨)

```json
{
    "camera_source": "0",
    "confidence_threshold": 0.5,
    "model_path": "best.pt",
    "alert_sound_enabled": true,
    "alert_sound_path": "assets/sounds/alert.wav"
}
```

### Camera Source 설정

| Type | Value Example | Description |
|------|---------------|-------------|
| USB | `"0"` | 첫 번째 USB 카메라 |
| USB | `"1"` | 두 번째 USB 카메라 |
| IP | `"rtsp://192.168.1.100:554/stream"` | IP 카메라 RTSP URL |

---

## Running the Application

### 기본 실행

```bash
python src/main.py
```

### 특정 카메라로 실행

```bash
# USB 카메라 인덱스 지정
python src/main.py --camera 1

# IP 카메라 URL 지정
python src/main.py --camera "rtsp://192.168.1.100:554/stream"
```

### 신뢰도 임계값 변경

```bash
python src/main.py --threshold 0.7
```

---

## Basic Usage

### 1. 시작하기
1. 애플리케이션 실행
2. 카메라가 자동으로 연결됨 (또는 설정에서 선택)
3. "Start" 버튼 클릭하여 모니터링 시작

### 2. 모니터링 중
- 실시간 카메라 피드 확인
- 불량 탐지 시 빨간 바운딩 박스 표시
- 불량 유형(thread/needle) 및 신뢰도 표시
- 시각적/청각적 알림 발생

### 3. 통계 확인
- 화면 우측에 실시간 통계 표시
  - 총 불량 수
  - thread 불량 수
  - needle 불량 수
  - 처리된 프레임 수

### 4. 종료
- "Stop" 버튼으로 모니터링 중지
- 최종 통계 확인 가능
- 창 닫기로 애플리케이션 종료

---

## Troubleshooting

### 모델 로드 실패
```
Error: MODEL_NOT_FOUND - 모델 파일(best.pt)을 찾을 수 없음
```
→ `best.pt` 파일이 프로젝트 루트에 있는지 확인

### 카메라 연결 실패
```
Error: CAMERA_CONNECT_FAILED - 카메라 연결 실패
```
→ 카메라 연결 상태 및 다른 프로그램의 카메라 사용 여부 확인

### GPU 사용 불가
```
Warning: CUDA_NOT_AVAILABLE - CPU 모드로 실행됩니다
```
→ NVIDIA 드라이버 및 CUDA Toolkit 설치 확인
```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"
```

### 낮은 FPS
- GPU 사용 중인지 확인
- 다른 GPU 사용 프로그램 종료
- 입력 해상도 낮춤 (설정에서 조정)

---

## Running Tests

```bash
# 전체 테스트 실행
pytest

# 단위 테스트만
pytest tests/unit/

# 통합 테스트
pytest tests/integration/

# 커버리지 포함
pytest --cov=src
```

---

## Project Structure

```
testproject/
├── best.pt                  # YOLO 모델
├── config.json              # 설정 파일 (자동 생성)
├── requirements.txt         # Python 의존성
├── src/
│   ├── main.py              # 진입점
│   ├── models/              # 데이터 모델
│   ├── services/            # 비즈니스 로직
│   ├── ui/                  # GUI 컴포넌트
│   └── utils/               # 유틸리티
├── tests/                   # 테스트
└── assets/
    └── sounds/
        └── alert.wav        # 알림 사운드
```
