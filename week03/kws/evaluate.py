import os

import hydra
import omegaconf
import pandas as pd
import torch

from src.module import KWS
from utils import omegaconf_extension


@omegaconf_extension
@hydra.main(
    version_base="1.2",
    config_path="conf",
    config_name="conv1d.yaml",
)
def main(conf: omegaconf.DictConfig) -> None:

    # Возвращаемся в директорию проекта.
    os.chdir(hydra.utils.get_original_cwd())

    # Используем GPU, если он доступен.
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    # Создаём ту же модель, что использовалась при обучении.
    module = KWS(conf)

    # Загружаем checkpoint.
    ckpt = torch.load(
        conf.init_weights,
        map_location="cpu",
        weights_only=False,
    )

    # Загружаем веса модели.
    # Метрики torchmetrics типа total из checkpoint не нужны.
    module.load_state_dict(
        {
            k: v
            for k, v in ckpt["state_dict"].items()
            if "total" not in k
        },
        strict=False,
    )

    module.to(device)
    module.eval()

    # Validation DataLoader.
    val_loader = module.val_dataloader()

    # Названия классов.
    class_names = list(
        conf.val_dataloader.dataset.idx_to_keyword
    )

    n_classes = len(class_names)

    # Строки = правильный класс.
    # Столбцы = предсказанный класс.
    confusion = torch.zeros(
        n_classes,
        n_classes,
        dtype=torch.long,
    )

    with torch.no_grad():
        for _, features, labels in val_loader:

            features = features.to(device)
            labels = labels.to(device)

            # Получаем log-probabilities.
            logprobs = module.model(features)

            # Выбираем класс с максимальной вероятностью.
            predictions = torch.argmax(
                logprobs,
                dim=1,
            )

            # Заполняем confusion matrix.
            for true_label, predicted_label in zip(
                labels,
                predictions,
            ):
                confusion[
                    true_label.item(),
                    predicted_label.item(),
                ] += 1

    # Общая accuracy.
    total_correct = confusion.diag().sum().item()
    total = confusion.sum().item()

    overall_accuracy = total_correct / total

    print()
    print("=" * 50)
    print(f"Overall accuracy: {overall_accuracy:.4f}")
    print("=" * 50)

    # Accuracy каждого класса.
    print()
    print("Per-class accuracy:")
    print()

    results = []

    for i, class_name in enumerate(class_names):

        class_total = confusion[i].sum().item()
        class_correct = confusion[i, i].item()

        accuracy = (
            class_correct / class_total
            if class_total > 0
            else 0.0
        )

        results.append(
            {
                "class": class_name,
                "correct": class_correct,
                "total": class_total,
                "accuracy": accuracy,
            }
        )

        print(
            f"{class_name:10s} "
            f"{accuracy:.4f} "
            f"({class_correct}/{class_total})"
        )

    # Confusion matrix в удобном виде.
    confusion_df = pd.DataFrame(
        confusion.numpy(),
        index=[
            f"true_{name}"
            for name in class_names
        ],
        columns=[
            f"pred_{name}"
            for name in class_names
        ],
    )

    print()
    print("Confusion matrix:")
    print()
    print(confusion_df.to_string())

    # Сохраняем результаты.
    confusion_df.to_csv(
        "confusion_matrix.csv"
    )

    pd.DataFrame(results).to_csv(
        "per_class_accuracy.csv",
        index=False,
    )

    print()
    print("Saved:")
    print("  confusion_matrix.csv")
    print("  per_class_accuracy.csv")


if __name__ == "__main__":
    main()