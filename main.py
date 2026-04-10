import random
import shutil
from pathlib import Path
import tensorflow as tf
import matplotlib.pyplot as plt
import cv2
import numpy as np
import os
from sklearn.metrics import confusion_matrix
import seaborn as sns


def move_random_images(source_dirs, dest_dir, num_per_dir):
    """
    Копирует случайные изображения из каждой исходной директории в целевую.

    Args:
        source_dirs: список исходных директорий
        dest_dir: целевая директория
        num_per_dir: количество изображений из каждой директории
    """
    # Создаем целевую директорию, если её нет
    Path(dest_dir).mkdir(parents=True, exist_ok=True)

    for source_dir in source_dirs:
        source_path = Path(source_dir)

        if not source_path.exists():
            print(f"Предупреждение: директория {source_dir} не найдена, пропускаем")
            continue

        # Собираем изображения только из текущей директории (не рекурсивно)
        images = []
        for file_path in source_path.iterdir():
            images.append(file_path)

        print(f"В директории {source_dir} найдено изображений: {len(images)}")

        # Проверяем количество
        num_to_copy = min(num_per_dir, len(images))
        if len(images) < num_per_dir:
            print(
                f"Предупреждение: в {source_dir} только {len(images)} изображений, копирую все"
            )

        # Выбираем случайные изображения
        selected_images = random.sample(images, num_to_copy)

        # Копируем выбранные изображения
        for img_path in selected_images:
            # Добавляем префикс с именем директории, чтобы избежать конфликтов
            dir_name = source_path.name  # "01" или "02"
            dest_filename = f"{dir_name}_{img_path.name}"
            dest_path = Path(dest_dir) / dest_filename

            # Обработка возможных конфликтов имен
            counter = 1
            original_dest = dest_path
            while dest_path.exists():
                stem = original_dest.stem
                suffix = original_dest.suffix
                dest_path = Path(dest_dir) / f"{stem}_{counter}{suffix}"
                counter += 1

            shutil.move(str(img_path), str(dest_path))
            print(f"Копирование: {img_path.name} -> {dest_path.name}")

        print(f"Из {source_dir} скопировано {num_to_copy} изображений\n")


def create_test_images_directory():
    # Исходные директории
    source_directories = ["2026/2026_03_16_DataSet/01", "2026/2026_03_16_DataSet/02"]

    # Целевая директория
    destination = "2026/test_images"

    # Перещаем несколько случайных изображений из каждой директории
    move_random_images(source_directories, destination, 100)

    source_directories = ["2026/2026_03_16_DataSet/02"]

    # Перещаем несколько случайных изображений из каждой директории
    move_random_images(source_directories, destination, 150)


def validate_model(model, history, class_names):

    # Создаём директорию с наименованием модели
    os.makedirs(model.name, exist_ok=True)

    print(model.summary())

    # График функции потерь
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="Тренировочные данные")
    plt.plot(history.history["val_loss"], label="Валидационные данные")
    plt.title("График функции потерь")
    plt.xlabel("Эпохи")
    plt.legend()
    plt.savefig(f"{model.name}/loss.png")
    plt.clf()

    # График точности
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["accuracy"], label="Тренировочные данные")
    plt.plot(history.history["val_accuracy"], label="Валидационные данные")
    plt.title("График точности")
    plt.xlabel("Эпохи")
    plt.legend()
    plt.savefig(f"{model.name}/accuracy.png")
    plt.clf()

    test_dir = "2026/test_images"
    test_files = [f for f in os.listdir(test_dir)]

    # Собираем все предсказания и реальные метки
    correct_num = 0
    incorrect_num = 0
    y_true, y_pred_list = [], []
    for filename in test_files:
        filepath = os.path.join(test_dir, filename)

        # Пытаемся определить фактический класс по имени файла
        actual_class = None
        for idx, name in enumerate(class_names):
            if name == filename.split("_")[0]:  # "01" или "02"
                actual_class = idx
                break

        if actual_class is None:
            print(f"Пропускаем файл с неизвестным классом: {filename}")
            continue

        img = cv2.imread(filepath)
        img = cv2.resize(img, (256, 256))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_array = np.array(img_rgb) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        Y_pred = model.predict(img_array)
        y_pred = int(np.argmax(Y_pred, axis=1)[0])

        if y_pred == actual_class:
            correct_num += 1
        else:
            incorrect_num += 1

        y_true.append(actual_class)
        y_pred_list.append(y_pred)

    # Выводим матрицу ошибок
    cm = confusion_matrix(y_true, y_pred_list, labels=list(range(len(class_names))))
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Матрица ошибок модели")
    plt.ylabel("Фактический класс")
    plt.xlabel("Спрогнозированный класс")
    plt.savefig(f"{model.name}/confusion_matrix.png")
    plt.clf()

    total = len(y_true)
    accuracy = correct_num / total if total > 0 else 0
    print(f"Всего тестовых изображений: {total}")
    print(f"Правильных прогнозов:  {correct_num} ({accuracy:.2%})")
    print(f"Неправильных прогнозов: {incorrect_num} ({1 - accuracy:.2%})")


if __name__ == "__main__":

    # Создаём директорию с тестовыми изображениями для тестирования обученной модели
    # create_test_images_directory()

    # Указываем размер изображения, который будет использоваться для обучения модели
    IMAGES_SHAPE = (256, 256)

    train_dir = "2026/2026_03_16_DataSet"

    # Определяем тренировочные данные для обучения модели (по умолчанию используется билинейная интерполяция)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        seed=123,
        subset="training",
        image_size=IMAGES_SHAPE,
        validation_split=0.2,
    )

    class_names = train_ds.class_names
    print(f"Наименования классов изображений: {class_names}")

    # Определяем тестовые данные для валидации модели
    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        seed=123,
        subset="validation",
        image_size=IMAGES_SHAPE,
        validation_split=0.2,
    )

    # Выводим загруженные изображения тренировочной выборки и их классы из первого набора (батча)
    for images, labels in train_ds.take(1):
        for i in range(9):
            image = images[i].numpy().astype("uint8")
            plt.imshow(image)
            plt.title(class_names[labels[i]])
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(f"train_images/train_images_{i}.png")
            plt.clf()

    # Слои аугментации (нужно для того, чтобы модель не переобучалась и на каждой эпохе были новые варианты изображений). Используется только во время обучения модели
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),  # Снимок глаза с разных сторон
            tf.keras.layers.RandomRotation(0.1),  # Наклон камеры
            tf.keras.layers.RandomContrast(0.3),  # Меняем яркость изображения
            tf.keras.layers.RandomBrightness(0.3),  # Изменяем контраст
        ],
        name="data_augmentation",
    )

    # Визуализация аугментации тренировочных изображений
    plt.figure(figsize=(5, 3))
    for images, labels in train_ds.take(1):
        for i in range(9):
            augmented = data_augmentation(images[:1], training=True)
            ax = plt.subplot(3, 3, i + 1)
            plt.imshow(augmented[0].numpy().astype("uint8"))
            plt.axis("off")
    plt.suptitle("Примеры аугментации тренировочных изображений")
    plt.savefig("train_images/augmentation_examples.png")
    plt.clf()

    results = {}

    # # Пробуем применить различные методы уменьшения размера изображения для увеличения качества модели
    # interpolation_methods = ["bilinear", "nearest", "bicubic", "lanczos3"]

    # for method in interpolation_methods:

    #     # Определяем тренировочные данные для обучения модели
    #     train_ds = tf.keras.utils.image_dataset_from_directory(
    #         train_dir,
    #         seed=123,
    #         subset="training",
    #         image_size=IMAGES_SHAPE,
    #         validation_split=0.2,
    #         interpolation=method,
    #     )

    #     class_names = train_ds.class_names

    #     # Определяем тестовые данные для валидации модели
    #     val_ds = tf.keras.utils.image_dataset_from_directory(
    #         train_dir,
    #         seed=123,
    #         subset="validation",
    #         image_size=IMAGES_SHAPE,
    #         validation_split=0.2,
    #         interpolation=method,
    #     )

    #     model = tf.keras.Sequential(
    #         [
    #             tf.keras.Input(shape=(256, 256, 3)),
    #             tf.keras.layers.Rescaling(1.0 / 255),  # Нормализуем данные
    #             tf.keras.layers.Conv2D(16, (3, 3), activation="relu"),
    #             tf.keras.layers.MaxPooling2D(),
    #             tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
    #             tf.keras.layers.MaxPooling2D(),
    #             tf.keras.layers.Flatten(),
    #             tf.keras.layers.Dropout(rate=0.2),
    #             tf.keras.layers.Dense(64, activation="relu"),
    #             tf.keras.layers.Dropout(rate=0.2),
    #             tf.keras.layers.Dense(10, activation="relu"),
    #             tf.keras.layers.Dropout(rate=0.2),
    #             tf.keras.layers.Dense(
    #                 len(class_names), activation="softmax"
    #             ),  # Количество выходных классов
    #         ],
    #         name=f"own_trained_model_{method}",
    #     )

    #     model.compile(
    #         optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    #         loss="sparse_categorical_crossentropy",
    #         metrics=["accuracy"],
    #     )

    #     history = model.fit(train_ds, validation_data=val_ds, epochs=3)

    #     validate_model(model, history, class_names)

    #     # Сохраняем лучший результат
    #     best_val_acc = max(history.history["val_accuracy"])
    #     best_val_loss = min(history.history["val_loss"])
    #     results[method] = {"val_accuracy": best_val_acc, "val_loss": best_val_loss}
    #     print(
    #         f"{method}: val_accuracy={best_val_acc:.4f}, val_loss={best_val_loss:.4f}"
    #     )

    best_method = "bilinear"   # max(results, key=lambda m: results[m]["val_accuracy"])
    # print(f"Лучший метод интерполяции: {best_method.upper()}")
    # print(f"val_accuracy: {results[best_method]['val_accuracy']:.4f}")
    # print(f"val_loss:     {results[best_method]['val_loss']:.4f}")

    # Определяем тренировочные данные для обучения модели с лучшим методом интерполяции
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        seed=123,
        subset="training",
        image_size=IMAGES_SHAPE,
        validation_split=0.2,
        interpolation=best_method,
    )

    # Определяем тестовые данные для валидации модели
    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        seed=123,
        subset="validation",
        image_size=IMAGES_SHAPE,
        validation_split=0.2,
        interpolation=best_method,
    )

    # print(
    #     "Вывод: увеличение количества эпох медленно, но приводит к увеличению качества модели. Попробуем применить аугментацию к тренировочным данным и обучить ту же самую модель..."
    # )

    # model = tf.keras.Sequential(
    #     [
    #         tf.keras.Input(shape=(256, 256, 3)),
    #         tf.keras.layers.Rescaling(1.0 / 255),  # Нормализуем данные
    #         data_augmentation,
    #         tf.keras.layers.Conv2D(16, (3, 3), activation="relu"),
    #         tf.keras.layers.MaxPooling2D(),
    #         tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
    #         tf.keras.layers.MaxPooling2D(),
    #         tf.keras.layers.Flatten(),
    #         tf.keras.layers.Dropout(rate=0.2),
    #         tf.keras.layers.Dense(64, activation="relu"),
    #         tf.keras.layers.Dropout(rate=0.2),
    #         tf.keras.layers.Dense(10, activation="relu"),
    #         tf.keras.layers.Dropout(rate=0.2),
    #         tf.keras.layers.Dense(
    #             len(class_names), activation="softmax"
    #         ),  # Количество выходных классов
    #     ],
    #     name="own_trained_model_with_aug",
    # )

    # model.compile(
    #     optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    #     loss="sparse_categorical_crossentropy",
    #     metrics=["accuracy"],
    # )

    # history = model.fit(train_ds, validation_data=val_ds, epochs=3)

    # validate_model(model, history, class_names)

    # print(
    #     "Вывод: аугментация данных не увеличила качество модели. Пробуем использовать предобученную модель..."
    # )

    # # Пробуем использовать предобученную модель EfficientNetB0
    # base_model = tf.keras.applications.EfficientNetB0(
    #     input_shape=(*IMAGES_SHAPE, 3), include_top=False, weights="imagenet"
    # )
    # base_model.trainable = False  # Замораживаем базовые веса

    # model = tf.keras.Sequential(
    #     [
    #         base_model,
    #         tf.keras.layers.GlobalAveragePooling2D(),
    #         tf.keras.layers.Dense(128, activation="relu"),
    #         tf.keras.layers.Dense(len(class_names)),
    #     ],
    #     name="EfficientNetB0",
    # )

    # model.compile(
    #     optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    #     loss="sparse_categorical_crossentropy",
    #     metrics=["accuracy"],
    # )

    # history = model.fit(train_ds, validation_data=val_ds, epochs=3)
    # validate_model(model, history, class_names)

    print(
        "Вывод: предобученная модель не увеличила качество модели. Попробуем обучить модель с большим количеством эпох..."
    )

    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(*IMAGES_SHAPE, 3)),
            tf.keras.layers.Rescaling(1.0 / 255),  # Нормализуем данные
            tf.keras.layers.Conv2D(16, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dropout(rate=0.2),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(rate=0.2),
            tf.keras.layers.Dense(10, activation="relu"),
            tf.keras.layers.Dropout(rate=0.2),
            tf.keras.layers.Dense(
                len(class_names), activation="softmax"
            ),  # Количество выходных классов
        ],
        name="best_own_trained_model",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    history = model.fit(train_ds, validation_data=val_ds, epochs=50)

    validate_model(model, history, class_names)

    model.save_weights("model.weights.h5")
