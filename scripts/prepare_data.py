"""
데이터 준비 유틸리티

라벨링된 데이터와 라벨 없는 데이터를 정리하고,
데이터셋 통계를 확인합니다.

사용법:
    python scripts/prepare_data.py --check data/labeled data/unlabeled
    python scripts/prepare_data.py --split data/raw --output data/prepared --ratio 0.8
"""

import argparse
import random
import shutil
from pathlib import Path
from collections import Counter


def check_dataset(labeled_dir: str, unlabeled_dir: str = None):
    """데이터셋 상태를 확인합니다."""
    labeled_path = Path(labeled_dir)

    print("=" * 50)
    print("데이터셋 통계")
    print("=" * 50)

    # 라벨 데이터 확인
    if labeled_path.exists():
        images_dir = labeled_path / "images" if (labeled_path / "images").exists() else labeled_path
        labels_dir = labeled_path / "labels" if (labeled_path / "labels").exists() else labeled_path

        image_files = list(images_dir.glob("*.jpg")) + \
                      list(images_dir.glob("*.jpeg")) + \
                      list(images_dir.glob("*.png"))

        label_files = list(labels_dir.glob("*.txt"))

        print(f"\n[라벨 데이터] {labeled_path}")
        print(f"  이미지: {len(image_files)}개")
        print(f"  라벨:   {len(label_files)}개")

        # 라벨 통계
        class_counts = Counter()
        total_boxes = 0

        for label_file in label_files:
            with open(label_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        class_id = int(parts[0])
                        class_counts[class_id] += 1
                        total_boxes += 1

        print(f"  총 바운딩 박스: {total_boxes}개")
        print(f"  클래스별 분포:")
        for cls, count in sorted(class_counts.items()):
            print(f"    Class {cls}: {count}개 ({count/total_boxes*100:.1f}%)")

    # 비라벨 데이터 확인
    if unlabeled_dir:
        unlabeled_path = Path(unlabeled_dir)
        if unlabeled_path.exists():
            image_files = list(unlabeled_path.glob("*.jpg")) + \
                          list(unlabeled_path.glob("*.jpeg")) + \
                          list(unlabeled_path.glob("*.png"))

            print(f"\n[비라벨 데이터] {unlabeled_path}")
            print(f"  이미지: {len(image_files)}개")


def split_dataset(
    source_dir: str,
    output_dir: str,
    train_ratio: float = 0.8,
    seed: int = 42,
):
    """데이터셋을 train/val로 분할합니다."""
    source = Path(source_dir)
    output = Path(output_dir)

    random.seed(seed)

    # 이미지 파일 찾기
    image_files = list(source.glob("*.jpg")) + \
                  list(source.glob("*.jpeg")) + \
                  list(source.glob("*.png"))

    random.shuffle(image_files)

    split_idx = int(len(image_files) * train_ratio)
    train_files = image_files[:split_idx]
    val_files = image_files[split_idx:]

    # 디렉토리 생성
    train_images = output / "train" / "images"
    train_labels = output / "train" / "labels"
    val_images = output / "val" / "images"
    val_labels = output / "val" / "labels"

    for d in [train_images, train_labels, val_images, val_labels]:
        d.mkdir(parents=True, exist_ok=True)

    # 파일 복사
    for img_path in train_files:
        shutil.copy(img_path, train_images / img_path.name)
        label_path = source / f"{img_path.stem}.txt"
        if label_path.exists():
            shutil.copy(label_path, train_labels / label_path.name)

    for img_path in val_files:
        shutil.copy(img_path, val_images / img_path.name)
        label_path = source / f"{img_path.stem}.txt"
        if label_path.exists():
            shutil.copy(label_path, val_labels / label_path.name)

    print(f"데이터셋 분할 완료:")
    print(f"  Train: {len(train_files)}개")
    print(f"  Val:   {len(val_files)}개")
    print(f"  출력:  {output}")


def organize_labeled_data(source_dir: str, output_dir: str):
    """
    이미지와 라벨이 섞여있는 폴더를 images/, labels/로 정리합니다.
    """
    source = Path(source_dir)
    output = Path(output_dir)

    images_out = output / "images"
    labels_out = output / "labels"
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    # 이미지 복사
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
        for img in source.glob(ext):
            shutil.copy(img, images_out / img.name)

    # 라벨 복사
    for txt in source.glob("*.txt"):
        # classes.txt 등 제외
        if txt.stem not in ['classes', 'data', 'notes']:
            shutil.copy(txt, labels_out / txt.name)

    print(f"정리 완료: {output}")
    print(f"  이미지: {len(list(images_out.glob('*')))}개")
    print(f"  라벨:   {len(list(labels_out.glob('*')))}개")


def main():
    parser = argparse.ArgumentParser(description="데이터셋 준비 유틸리티")

    subparsers = parser.add_subparsers(dest='command', help='명령어')

    # check 명령
    check_parser = subparsers.add_parser('check', help='데이터셋 상태 확인')
    check_parser.add_argument('labeled', help='라벨 데이터 디렉토리')
    check_parser.add_argument('--unlabeled', '-u', help='비라벨 데이터 디렉토리')

    # split 명령
    split_parser = subparsers.add_parser('split', help='데이터셋 분할')
    split_parser.add_argument('source', help='원본 데이터 디렉토리')
    split_parser.add_argument('--output', '-o', required=True, help='출력 디렉토리')
    split_parser.add_argument('--ratio', '-r', type=float, default=0.8, help='Train 비율')

    # organize 명령
    org_parser = subparsers.add_parser('organize', help='이미지/라벨 정리')
    org_parser.add_argument('source', help='원본 디렉토리')
    org_parser.add_argument('--output', '-o', required=True, help='출력 디렉토리')

    args = parser.parse_args()

    if args.command == 'check':
        check_dataset(args.labeled, args.unlabeled)
    elif args.command == 'split':
        split_dataset(args.source, args.output, args.ratio)
    elif args.command == 'organize':
        organize_labeled_data(args.source, args.output)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
