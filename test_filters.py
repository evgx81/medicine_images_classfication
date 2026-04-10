import cv2
import matplotlib.pyplot as plt

img = cv2.cvtColor(cv2.imread("2026/test_images/01_0024-01.jpg"), cv2.COLOR_BGR2RGB)

methods = {
    "NEAREST":  cv2.INTER_NEAREST,
    "BILINEAR": cv2.INTER_LINEAR,
    "BICUBIC":  cv2.INTER_CUBIC,
    "LANCZOS":  cv2.INTER_LANCZOS4,
}

plt.imshow(img)
plt.title("Оригинал")
plt.axis("off")
plt.savefig("img_without_interpolation.png")

fig, axes = plt.subplots(2, 2, figsize=(10, 8))  # 2 ряда, 2 колонки
axes = axes.flatten() 
for ax, (name, method) in zip(axes, methods.items()):
    resized = cv2.resize(img, (256, 256), interpolation=method)
    ax.imshow(resized)
    ax.set_title(name)
    ax.axis("off")

plt.suptitle("Сравнение методов интерполяции")
plt.tight_layout()
plt.savefig("interpolation_comparison.png")