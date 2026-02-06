# 학습 스크립트 사용 가이드

## 데이터 폴더 구조

```
data/
├── labeled/              # 라벨링된 데이터
│   ├── images/
│   │   ├── img001.jpg
│   │   ├── img002.jpg
│   │   └── ...
│   └── labels/           # YOLO 형식 (.txt)
│       ├── img001.txt
│       ├── img002.txt
│       └── ...
│
└── unlabeled/            # 라벨 없는 데이터
    ├── img101.jpg
    ├── img102.jpg
    └── ...
```

## YOLO 라벨 형식

각 `.txt` 파일의 형식:
```
<class_id> <x_center> <y_center> <width> <height>
```

예시 (`img001.txt`):
```
0 0.5 0.5 0.1 0.2
1 0.3 0.7 0.15 0.1
```

- `class_id`: 0=thread, 1=needle
- 좌표는 0~1 사이로 정규화

---

## 1. 간단한 Fine-tuning (라벨 데이터만)

```bash
# dataset.yaml이 있는 경우
python scripts/quick_train.py --model best.pt --data data/dataset.yaml --epochs 30

# 이미지/라벨 폴더만 있는 경우
python scripts/quick_train.py --model best.pt --images data/labeled/images --labels data/labeled/labels --epochs 30
```

---

## 2. Semi-Supervised Learning (라벨 + 비라벨 데이터)

### 방법 A: 설정 파일 사용

1. `training_config.yaml` 수정:
```yaml
base_model: "best.pt"
labeled_images: "data/labeled/images"
labeled_labels: "data/labeled/labels"
unlabeled_images: "data/unlabeled"
mode: "single"        # 또는 "self-training"
confidence: 0.7
epochs: 30
```

2. 실행:
```bash
python scripts/semi_supervised_train.py --config scripts/training_config.yaml
```

### 방법 B: 명령줄 인자 사용

```bash
# Single iteration (한 번만)
python scripts/semi_supervised_train.py \
    --base-model best.pt \
    --labeled-images data/labeled/images \
    --labeled-labels data/labeled/labels \
    --unlabeled-images data/unlabeled \
    --confidence 0.7 \
    --epochs 30

# Self-training (여러 번 반복)
python scripts/semi_supervised_train.py \
    --base-model best.pt \
    --labeled-images data/labeled/images \
    --labeled-labels data/labeled/labels \
    --unlabeled-images data/unlabeled \
    --mode self-training \
    --iterations 3 \
    --confidence 0.8 \
    --epochs 20
```

---

## 3. 데이터 준비 유틸리티

```bash
# 데이터셋 상태 확인
python scripts/prepare_data.py check data/labeled --unlabeled data/unlabeled

# 이미지/라벨 정리 (섞여있는 폴더 → images/, labels/ 분리)
python scripts/prepare_data.py organize raw_data --output data/labeled

# Train/Val 분할
python scripts/prepare_data.py split data/all --output data/split --ratio 0.8
```

---

## 학습 결과

학습 후 결과물 위치:
```
runs/
└── semi_supervised/
    └── 20240205_143022/       # 타임스탬프
        ├── pseudo_iter_0/     # 생성된 pseudo-label
        ├── combined_dataset/  # 합쳐진 데이터셋
        ├── train_iter_0/      # 학습 결과
        │   └── weights/
        │       ├── best.pt    # 최고 성능 모델
        │       └── last.pt    # 마지막 모델
        └── best_final.pt      # 최종 모델 (복사본)
```

---

## 권장 설정

| 상황 | confidence | epochs | mode |
|------|------------|--------|------|
| 라벨 데이터 충분 (500+) | 0.7 | 30 | single |
| 라벨 데이터 적음 (<100) | 0.8 | 20 | self-training |
| 비라벨 데이터 많음 | 0.75 | 25 | self-training |

---

## 주의사항

1. **GPU 메모리 부족 시**: `--batch-size 8` 또는 `4`로 줄이기
2. **Overfitting 방지**: epochs를 너무 높이지 않기 (30 이하 권장)
3. **Pseudo-label 품질**: confidence를 너무 낮추면 노이즈 증가
4. **기존 데이터 포함**: 새 데이터만 학습하면 기존 성능 저하 (catastrophic forgetting)
