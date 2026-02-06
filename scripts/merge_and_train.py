"""
여러 라벨 폴더를 합쳐서 Semi-Supervised 학습을 진행합니다.

사용법:
    python scripts/merge_and_train.py
"""

import shutil
import yaml
import random
from pathlib import Path
from datetime import datetime

from ultralytics import YOLO


def merge_labeled_datasets(
    labeled_dirs: list,
    output_dir: Path,
    val_split: float = 0.1,
):
    """
    여러 라벨 데이터셋을 하나로 합칩니다.

    Args:
        labeled_dirs: [(images_dir, labels_dir, prefix), ...] 형태의 리스트
        output_dir: 출력 디렉토리
        val_split: validation 비율
    """
    train_images = output_dir / "train" / "images"
    train_labels = output_dir / "train" / "labels"
    val_images = output_dir / "val" / "images"
    val_labels = output_dir / "val" / "labels"

    for d in [train_images, train_labels, val_images, val_labels]:
        d.mkdir(parents=True, exist_ok=True)

    all_files = []  # (image_path, label_path, prefix)

    for images_dir, labels_dir, prefix in labeled_dirs:
        images_path = Path(images_dir)
        labels_path = Path(labels_dir)

        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
            for img in images_path.glob(ext):
                label = labels_path / f"{img.stem}.txt"
                if label.exists():
                    all_files.append((img, label, prefix))

    print(f"총 라벨 데이터: {len(all_files)}개")

    # 셔플 후 분할
    random.shuffle(all_files)
    val_count = int(len(all_files) * val_split)
    val_files = all_files[:val_count]
    train_files = all_files[val_count:]

    # 복사
    for img, label, prefix in train_files:
        new_name = f"{prefix}_{img.name}"
        shutil.copy(img, train_images / new_name)
        shutil.copy(label, train_labels / f"{prefix}_{label.name}")

    for img, label, prefix in val_files:
        new_name = f"{prefix}_{img.name}"
        shutil.copy(img, val_images / new_name)
        shutil.copy(label, val_labels / f"{prefix}_{label.name}")

    print(f"Train: {len(train_files)}개, Val: {len(val_files)}개")

    return len(train_files), len(val_files)


def generate_pseudo_labels(
    model: YOLO,
    unlabeled_dir: Path,
    output_dir: Path,
    confidence: float = 0.7,
):
    """비라벨 이미지에 pseudo-label 생성"""

    pseudo_images = output_dir / "train" / "images"
    pseudo_labels = output_dir / "train" / "labels"

    results = model.predict(
        source=str(unlabeled_dir),
        conf=confidence,
        save=False,
        verbose=False,
    )

    count = 0
    for result in results:
        image_path = Path(result.path)

        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes
            mask = boxes.conf >= confidence

            if mask.any():
                # 이미지 복사
                new_name = f"pseudo_{image_path.name}"
                shutil.copy(image_path, pseudo_images / new_name)

                # 라벨 생성
                label_file = pseudo_labels / f"pseudo_{image_path.stem}.txt"
                with open(label_file, 'w') as f:
                    for i in range(len(boxes)):
                        if mask[i]:
                            cls = int(boxes.cls[i])
                            x, y, w, h = boxes.xywhn[i].tolist()
                            f.write(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

                count += 1

    print(f"Pseudo-label 생성: {count}개")
    return count


def create_dataset_yaml(output_dir: Path, class_names: list):
    """dataset.yaml 생성"""
    yaml_path = output_dir / "dataset.yaml"

    config = {
        'path': str(output_dir.absolute()),
        'train': 'train/images',
        'val': 'val/images',
        'names': {i: name for i, name in enumerate(class_names)},
    }

    with open(yaml_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

    return yaml_path


def main():
    # 설정
    BASE_DIR = Path("C:/Users/User/Desktop/testproject")
    DATA_DIR = BASE_DIR / "data"

    # 라벨 데이터 경로 (균형 맞춘 데이터)
    labeled_datasets = [
        (DATA_DIR / "labeled_thread_1000" / "images",
         DATA_DIR / "labeled_thread_1000" / "labels",
         "thread"),
        (DATA_DIR / "labeled_needle" / "images",
         DATA_DIR / "labeled_needle" / "labels",
         "needle"),
    ]

    # 비라벨 데이터
    unlabeled_dir = DATA_DIR / "unlabeled_aug"

    # 모델 설정
    pseudo_model = BASE_DIR / "best.pt"  # pseudo-label 생성용 (기존 학습된 모델)
    train_model = "yolo11m.pt"  # 학습용 (더 큰 모델, 자동 다운로드)

    # 클래스 이름 (YOLO 형식: 0=needle, 1=thread)
    class_names = ["needle", "thread"]

    # 출력 디렉토리
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = BASE_DIR / "runs" / "combined_train" / timestamp
    dataset_dir = output_dir / "dataset"

    print("=" * 60)
    print("Combined Semi-Supervised Training")
    print("=" * 60)
    print(f"Thread 데이터: {DATA_DIR / 'labeled_thread_1000'}")
    print(f"Needle 데이터: {DATA_DIR / 'labeled_needle'}")
    print(f"Unlabeled 데이터: {unlabeled_dir}")
    print(f"Pseudo-label 모델: {pseudo_model}")
    print(f"학습 모델: {train_model}")
    print("=" * 60)

    # 1. 라벨 데이터 합치기
    print("\n[STEP 1] 라벨 데이터 합치기...")
    merge_labeled_datasets(labeled_datasets, dataset_dir, val_split=0.1)

    # 2. Pseudo-label 생성 (기존 best.pt 사용)
    print("\n[STEP 2] Pseudo-label 생성...")
    pseudo_label_model = YOLO(str(pseudo_model))
    generate_pseudo_labels(pseudo_label_model, unlabeled_dir, dataset_dir, confidence=0.7)

    # 3. dataset.yaml 생성
    print("\n[STEP 3] Dataset YAML 생성...")
    yaml_path = create_dataset_yaml(dataset_dir, class_names)
    print(f"생성됨: {yaml_path}")

    # 4. 학습 (yolo11m 사용)
    print("\n[STEP 4] 학습 시작...")
    print("=" * 60)

    train_model_instance = YOLO(train_model)
    train_model_instance.train(
        data=str(yaml_path),
        epochs=50,
        batch=16,
        imgsz=640,
        lr0=0.001,
        lrf=0.01,
        project=str(output_dir),
        name="train",
        exist_ok=True,
        pretrained=True,
        patience=10,
        save=True,
        plots=True,
    )

    # 최종 모델 복사
    best_model = output_dir / "train" / "weights" / "best.pt"
    final_model = BASE_DIR / "best_final.pt"

    if best_model.exists():
        shutil.copy(best_model, final_model)
        print(f"\n최종 모델 저장: {final_model}")

    print("\n" + "=" * 60)
    print("학습 완료!")
    print("=" * 60)


if __name__ == "__main__":
    main()
