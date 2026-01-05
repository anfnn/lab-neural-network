"""
Холст для рисования геометрических фигур мышью
Строго по требованиям лабораторной работы
"""

import tkinter as tk
from PIL import Image, ImageDraw
import numpy as np


class DrawingCanvas:
    """Класс холста для рисования"""

    def __init__(self, parent, width=200, height=200):
        """
        Инициализация холста

        Args:
            parent: родительский виджет
            width: ширина холста
            height: высота холста
        """
        self.width = width
        self.height = height

        # Создание холста
        self.canvas = tk.Canvas(parent, width=width, height=height, bg='white')
        self.canvas.pack(pady=10)

        # Привязка событий мыши
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonPress-1>", self.start_drawing)

        # Инициализация изображения
        self.image = Image.new("L", (width, height), 255)
        self.draw_image = ImageDraw.Draw(self.image)

        # Толщина кисти
        self.brush_size = 15

        # Координаты предыдущей точки
        self.last_x = None
        self.last_y = None

    def start_drawing(self, event):
        """Начало рисования"""
        self.last_x = event.x
        self.last_y = event.y

    def draw(self, event):
        """Рисование линии"""
        if self.last_x is None or self.last_y is None:
            self.start_drawing(event)
            return

        x, y = event.x, event.y

        # Рисование на холсте Tkinter
        self.canvas.create_line(self.last_x, self.last_y, x, y,
                                width=self.brush_size, fill='black',
                                capstyle=tk.ROUND, smooth=tk.TRUE)

        # Рисование на изображении PIL
        self.draw_image.line([self.last_x, self.last_y, x, y],
                             fill=0, width=self.brush_size)

        self.last_x = x
        self.last_y = y

    def clear(self):
        """Очистка холста"""
        self.canvas.delete("all")
        self.image = Image.new("L", (self.width, self.height), 255)
        self.draw_image = ImageDraw.Draw(self.image)
        self.last_x = None
        self.last_y = None

    def get_image_array(self, size=(20, 20)):
        """
        Получение изображения в виде массива

        Args:
            size: размер выходного изображения

        Returns:
            Нормализованный массив пикселей
        """
        # Изменение размера
        resized = self.image.resize(size, Image.LANCZOS)

        # Преобразование в массив
        img_array = np.array(resized, dtype=np.float32)

        # Инвертирование
        img_array = 255 - img_array

        # Бинаризация
        img_array[img_array < 128] = 0
        img_array[img_array >= 128] = 255

        # Нормализация
        img_array = img_array / 255.0

        # Преобразование в одномерный массив
        return img_array.flatten()

    def load_image(self, image_array, size=(20, 20)):
        """Загрузка изображения из массива"""
        self.clear()

        # Восстанавливаем 20x20 изображение
        img_20x20 = (image_array.reshape(size) * 255).astype(np.uint8)
        img_20x20 = 255 - img_20x20  # инвертируем: 0=белый → 255=чёрный

        # Масштабируем до размера холста (например, 200x200)
        small_img = Image.fromarray(img_20x20, mode='L')
        large_img = small_img.resize((self.width, self.height), Image.NEAREST)

        # Конвертируем в PhotoImage
        self.tk_image = tk.PhotoImage(width=self.width, height=self.height)
        # Формируем данные для PhotoImage: список строк вида "{#rrggbb #rrggbb ...}"
        pixels = []
        for y in range(self.height):
            row = []
            for x in range(self.width):
                val = large_img.getpixel((x, y))
                # Преобразуем в hex цвет (серый оттенок)
                hex_color = f"#{val:02x}{val:02x}{val:02x}"
                row.append(hex_color)
            pixels.append('{' + ' '.join(row) + '}')
        self.tk_image.put(' '.join(pixels))

        # Отображаем на холсте (и сохраняем ссылку!)
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_image)