"""
간단한 Fine-tuning 스크립트

기존 모델에 새 데이터를 추가 학습합니다.
Semi-supervised 없이 라벨 데이터만 사용할 때 사용하세요.

사용법:
    python scripts/quick_train.py --model best.pt --data data/dataset.yaml --epochs 30
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def train(
    model_path: str,
    data_yaml: str,
    epochs: int = 30,
    batch_size: int = 16,
    image_size: int = 640,
    learning_rate: float = 0.001,
    output_dir: str = "runs/train",
    resume: bool = False,
):
    """기존 모델을 fine-tuning 합니다."""

    print("=" * 50)
    print("YOLO Fine-tuning")
    print("=" * 50)
    print(f"모델: {model_path}")
    print(f"데이터: {data_yaml}")
    print(f"Epochs: {epochs}")
    print(f"Batch: {batch_size}")
    print(f"LR: {learning_rate}")
    print("=" * 50)

    model = YOLO(model_path)

    if resume:
        # 이전 학습 이어서
        results = model.train(resume=True)
    else:
        # 새로운 fine-tuning
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch_size,
            imgsz=image_size,
            lr0=learning_rate,
            lrf=0.01,
            project=output_dir,
            exist_ok=True,
            pretrained=True,
            patience=10,  # Early stopping
            save=True,
            plots=True,
        )

    print("\n학습 완료!")
    print(f"결과: {output_dir}")

    return results


def create_dataset_yaml(
    images_dir: str,
    labels_dir: str,
    output_path: str,
    class_names: list = None,
    val_split: float = 0.1,
):
    """간단한 dataset.yaml을 생성합니다."""
    import yaml
    import random
    import shutil

    images_path = Path(images_dir)
    labels_path = Path(labels_dir)
    output = Path(output_path)

    # 출력 디렉토리 구조 생성
    train_images = output / "train" / "images"
    train_labels = output / "train" / "labels"
    val_images = output / "val" / "images"
    val_labels = output / "val" / "labels"

    for d in [train_images, train_labels, val_images, val_labels]:
        d.mkdir(parents=True, exist_ok=True)

    # 이미지 목록
    image_files = list(images_path.glob("*.jpg")) + \
                  list(images_path.glob("*.png")) + \
                  list(images_path.glob("*.jpeg"))

    random.shuffle(image_files)

    val_count = int(len(image_files) * val_split)
    val_files = image_files[:val_count]
    train_files = image_files[val_count:]

    # 파일 복사
    for img in train_files:
        shutil.copy(img, train_images / img.name)
        lbl = labels_path / f"{img.stem}.txt"
        if lbl.exists():
            shutil.copy(lbl, train_labels / lbl.name)

    for img in val_files:
        shutil.copy(img, val_images / img.name)
        lbl = labels_path / f"{img.stem}.txt"
        if lbl.exists():
            shutil.copy(lbl, val_labels / lbl.name)

    # YAML 생성
    class_names = class_names or ["thread", "needle"]
    config = {
        'path': str(output.absolute()),
        'train': 'train/images',
        'val': 'val/images',
        'names': {i: name for i, name in enumerate(class_names)},
    }

    yaml_path = output / "dataset.yaml"
    with open(yaml_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

    print(f"Dataset YAML 생성: {yaml_path}")
    print(f"Train: {len(train_files)}개, Val: {len(val_files)}개")

    return str(yaml_path)


def main():
    parser = argparse.ArgumentParser(description="YOLO Fine-tuning")

    parser.add_argument('--model', '-m', type=str, default='best.pt',
                        help='기본 모델 경로')
    parser.add_argument('--data', '-d', type=str,
                        help='dataset.yaml 경로')
    parser.add_argument('--images', type=str,
                        help='이미지 디렉토리 (--data 대신 사용)')
    parser.add_argument('--labels', type=str,
                        help='라벨 디렉토리 (--data 대신 사용)')
    parser.add_argument('--epochs', '-e', type=int, default=30)
    parser.add_argument('--batch', '-b', type=int, default=16)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--output', '-o', type=str, default='runs/train')
    parser.add_argument('--resume', action='store_true',
                        help='이전 학습 이어서')

    args = parser.parse_args()

    # dataset.yaml 결정
    if args.data:
        data_yaml = args.data
    elif args.images and args.labels:
        data_yaml = create_dataset_yaml(
            args.images, args.labels,
            Path(args.output) / "dataset"
        )
    else:
        parser.error("--data 또는 --images, --labels 필요")

    # 학습 실행
    train(
        model_path=args.model,
        data_yaml=data_yaml,
        epochs=args.epochs,
        batch_size=args.batch,
        image_size=args.imgsz,
        learning_rate=args.lr,
        output_dir=args.output,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
