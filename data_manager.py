"""
Управление обучающей выборкой
Строго по требованиям лабораторной работы
"""

import json
import os
import numpy as np


class DataManager:
    """Класс для управления обучающей выборкой"""

    def __init__(self, data_file='data/training_data.json'):
        """
        Инициализация менеджера данных

        Args:
            data_file: файл для хранения данных
        """
        self.data_file = data_file
        self.training_data = []

        # Определение геометрических фигур (не менее 8)
        self.shapes = [
            'Круг', 'Квадрат', 'Треугольник', 'Прямоугольник',
            'Ромб', 'Звезда', 'Сердце', 'Шестиугольник'
        ]

        # Создание директории для данных
        os.makedirs(os.path.dirname(data_file), exist_ok=True)

        # Загрузка существующих данных
        self.load_data()

    def add_sample(self, image_array, shape_index):
        """
        Добавление нового образца в обучающую выборку

        Args:
            image_array: массив пикселей изображения
            shape_index: индекс геометрической фигуры
        """
        # Преобразование в список для сериализации
        sample = {
            'image': image_array.tolist(),
            'label': shape_index
        }

        self.training_data.append(sample)
        self.save_data()

        print(f"Добавлен образец: {self.shapes[shape_index]}")
        print(f"Всего образцов: {len(self.training_data)}")
        return True

    def remove_sample(self, index):
        """
        Удаление образца из обучающей выборки

        Args:
            index: индекс удаляемого образца

        Returns:
            bool: успех операции
        """
        if 0 <= index < len(self.training_data):
            removed_shape = self.shapes[self.training_data[index]['label']]
            del self.training_data[index]
            self.save_data()
            print(f"Удален образец {index}: {removed_shape}")
            return True
        return False

    def update_sample(self, index, image_array=None, shape_index=None):
        """
        Обновление образца в обучающей выборке

        Args:
            index: индекс обновляемого образца
            image_array: новый массив пикселей (опционально)
            shape_index: новый индекс фигуры (опционально)

        Returns:
            bool: успех операции
        """
        if 0 <= index < len(self.training_data):
            if image_array is not None:
                self.training_data[index]['image'] = image_array.tolist()
            if shape_index is not None:
                self.training_data[index]['label'] = shape_index

            self.save_data()
            print(f"Обновлен образец {index}")
            return True
        return False

    def get_sample(self, index):
        """
        Получение образца по индексу

        Args:
            index: индекс образца

        Returns:
            dict: данные образца или None
        """
        if 0 <= index < len(self.training_data):
            return self.training_data[index]
        return None

    def get_training_arrays(self):
        """
        Получение данных в формате для обучения

        Returns:
            X: входные данные
            y: целевые значения
        """
        if not self.training_data:
            return np.array([]), np.array([])

        X = []
        y = []

        for sample in self.training_data:
            X.append(sample['image'])

            # Создание one-hot вектора
            label_vector = [0] * len(self.shapes)
            label_vector[sample['label']] = 1
            y.append(label_vector)

        return np.array(X), np.array(y)

    def save_data(self):
        """Сохранение данных в файл"""
        with open(self.data_file, 'w') as f:
            json.dump(self.training_data, f)

    def load_data(self):
        """Загрузка данных из файла"""
        if os.path.exists(self.data_file):
            with open(self.data_file, 'r') as f:
                self.training_data = json.load(f)
            print(f"Загружено {len(self.training_data)} образцов")
        else:
            print("Файл данных не найден, создана новая выборка")
            self.training_data = []

    def get_sample_count(self):
        """Получение количества образцов"""
        return len(self.training_data)

    def get_shape_name(self, index):
        """Получение названия фигуры по индексу"""
        if 0 <= index < len(self.shapes):
            return self.shapes[index]
        return "Неизвестно"

    def get_statistics(self):
        """Получение статистики по выборке"""
        stats = {}
        for shape in self.shapes:
            stats[shape] = 0

        for sample in self.training_data:
            shape_name = self.shapes[sample['label']]
            stats[shape_name] += 1

        return stats