"""
Основной файл приложения для распознавания геометрических фигур
Строго по требованиям лабораторной работы
"""

import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np

from neural_network import NeuralNetwork
from drawing_canvas import DrawingCanvas
from data_manager import DataManager


class NeuralNetworkApp:
    """Основной класс приложения"""

    def __init__(self, root):
        """
        Инициализация приложения

        Args:
            root: корневое окно Tkinter
        """
        self.root = root
        self.root.title("Распознавание геометрических фигур - Лабораторная работа №5")
        self.root.geometry("700x500")

        # Инициализация менеджера данных
        self.data_manager = DataManager()

        # Инициализация нейронной сети
        self.nn = None
        self.init_neural_network()

        # Создание интерфейса
        self.create_widgets()

        print("Приложение инициализировано успешно")

    def init_neural_network(self):
        """Инициализация нейронной сети"""
        input_size = 400  # 20x20 пикселей
        hidden_size = 25
        output_size = len(self.data_manager.shapes)  # 8 фигур

        self.nn = NeuralNetwork(input_size, hidden_size, output_size)
        print(f"Нейронная сеть инициализирована: {input_size}-{hidden_size}-{output_size}")

    def create_widgets(self):
        """Создание элементов интерфейса"""
        # Основной фрейм
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Настройка расширения
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        # Левая панель - рисование
        left_frame = ttk.LabelFrame(main_frame, text="Рисование фигуры", padding="10")
        left_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))

        # Холст для рисования
        self.drawing_canvas = DrawingCanvas(left_frame, width=200, height=200)

        # Кнопки управления рисованием
        button_frame = ttk.Frame(left_frame)
        button_frame.pack(pady=5)

        ttk.Button(button_frame, text="Очистить",
                   command=self.drawing_canvas.clear).pack(side=tk.LEFT, padx=5)

        ttk.Button(button_frame, text="Распознать",
                   command=self.recognize_drawing).pack(side=tk.LEFT, padx=5)

        # Поле для вывода результата
        self.result_label = ttk.Label(left_frame, text="Результат: ",
                                      font=('Arial', 10), wraplength=180)
        self.result_label.pack(pady=10)

        # Правая панель - управление выборкой
        right_frame = ttk.LabelFrame(main_frame, text="Управление обучающей выборкой", padding="10")
        right_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Выбор фигуры
        ttk.Label(right_frame, text="Тип фигуры для обучения:").pack(anchor=tk.W, pady=(0, 5))

        self.shape_var = tk.StringVar()
        self.shape_combo = ttk.Combobox(right_frame, textvariable=self.shape_var,
                                        values=self.data_manager.shapes,
                                        state="readonly", width=20)
        self.shape_combo.pack(fill=tk.X, pady=(0, 10))
        self.shape_combo.current(0)

        # Кнопка добавления в выборку
        ttk.Button(right_frame, text="Добавить рисунок в выборку",
                   command=self.add_to_training).pack(fill=tk.X, pady=5)

        # Кнопка обучения сети
        ttk.Button(right_frame, text="Обучить нейронную сеть",
                   command=self.train_network).pack(fill=tk.X, pady=5)

        # Информация о выборке
        info_frame = ttk.LabelFrame(right_frame, text="Информация о выборке", padding="10")
        info_frame.pack(fill=tk.BOTH, expand=True, pady=10)

        self.info_text = tk.Text(info_frame, height=6, width=25, font=('Arial', 9))
        self.info_text.pack(fill=tk.BOTH, expand=True)

        # Панель управления выборкой
        manage_frame = ttk.LabelFrame(right_frame, text="Управление элементами выборки", padding="10")
        manage_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        ttk.Label(manage_frame, text="Индекс образца:").pack(anchor=tk.W)

        self.sample_index_var = tk.StringVar()
        ttk.Entry(manage_frame, textvariable=self.sample_index_var, width=10).pack(pady=(0, 5))

        button_frame2 = ttk.Frame(manage_frame)
        button_frame2.pack(fill=tk.X, pady=5)

        # Кнопки управления
        ttk.Button(button_frame2, text="Удалить",
                   command=self.remove_sample).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)

        ttk.Button(button_frame2, text="Просмотреть",
                   command=self.view_sample).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)

        # Обновление информации
        self.update_info()

    def add_to_training(self):
        """Добавление текущего рисунка в обучающую выборку"""
        # Получение массива изображения
        image_array = self.drawing_canvas.get_image_array()

        # Проверка, что изображение не пустое
        if np.max(image_array) < 0.1:
            messagebox.showwarning("Предупреждение",
                                   "Нарисуйте фигуру перед добавлением в выборку")
            return

        # Получение выбранной фигуры
        shape_index = self.shape_combo.current()
        shape_name = self.data_manager.shapes[shape_index]

        # Добавление в выборку
        self.data_manager.add_sample(image_array, shape_index)

        # Очистка холста
        self.drawing_canvas.clear()

        # Обновление информации
        self.update_info()

        messagebox.showinfo("Успех",
                            f"Фигура '{shape_name}' добавлена в обучающую выборку")

    def train_network(self):
        """Обучение нейронной сети"""
        # Получение данных
        X, y = self.data_manager.get_training_arrays()

        if len(X) == 0:
            messagebox.showwarning("Предупреждение",
                                   "Обучающая выборка пуста. Добавьте образцы.")
            return

        # Проверка минимального количества образцов
        total_samples = len(X)

        if total_samples < 10:
            response = messagebox.askyesno("Предупреждение",
                                           f"Мало образцов ({total_samples}). Рекомендуется минимум 10. Продолжить?")
            if not response:
                return

        # Проверка распределения по классам
        class_counts = [0] * len(self.data_manager.shapes)
        for sample in self.data_manager.training_data:
            class_counts[sample['label']] += 1

        # Показ информации о выборке
        distribution_text = "Распределение по фигурам:\n"
        for i, count in enumerate(class_counts):
            distribution_text += f"{self.data_manager.shapes[i]}: {count}\n"

        print(f"Начинаю обучение на {total_samples} образцах...")
        print(distribution_text)

        # Обучение сети
        try:
            self.nn.train(X, y, epochs=1000, learning_rate=0.01)

            messagebox.showinfo("Успех",
                                f"Нейронная сеть успешно обучена!\n"
                                f"Обучено на {total_samples} образцах.")

        except Exception as e:
            messagebox.showerror("Ошибка обучения", f"Ошибка при обучении:\n{str(e)}")
            print(f"Ошибка обучения: {e}")

    def recognize_drawing(self):
        """Распознавание нарисованной фигуры"""
        # Проверка, есть ли данные для обучения
        if self.data_manager.get_sample_count() == 0:
            messagebox.showwarning("Предупреждение",
                                   "Сначала добавьте образцы в обучающую выборку.")
            return

        # Проверка, что сеть обучена
        if not self.nn.trained:
            messagebox.showwarning("Предупреждение",
                                   "Сначала обучите нейронную сеть.")
            return

        # Получение массива изображения
        image_array = self.drawing_canvas.get_image_array()

        # Проверка, что изображение не пустое
        if np.sum(image_array) < 5:
            messagebox.showwarning("Предупреждение",
                                   "Изображение слишком пустое. Нарисуйте четче.")
            return

        # Предсказание
        X = np.array([image_array])
        predictions = self.nn.predict(X)[0]

        # Нахождение наиболее вероятной фигуры
        predicted_index = np.argmax(predictions)
        confidence = predictions[predicted_index] * 100

        # Формирование результата
        if confidence < 40:
            result_text = "Результат: НЕОПРЕДЕЛЕНО\n"
            result_text += f"Макс. уверенность: {confidence:.1f}%\n\n"
            result_text += "Возможные варианты:\n"
        else:
            result_text = f"Результат: {self.data_manager.shapes[predicted_index]}\n"
            result_text += f"Уверенность: {confidence:.1f}%\n\n"

        # Сортировка вариантов по убыванию уверенности
        sorted_indices = np.argsort(predictions)[::-1]

        for i, idx in enumerate(sorted_indices[:3]):  # Только топ-3
            prob = predictions[idx] * 100
            if prob > 10:  # Показывать только если вероятность > 10%
                marker = "→ " if i == 0 else "  "
                result_text += f"{marker}{self.data_manager.shapes[idx]}: {prob:.1f}%\n"

        self.result_label.config(text=result_text)

    def update_info(self):
        """Обновление информации о выборке"""
        count = self.data_manager.get_sample_count()

        self.info_text.delete(1.0, tk.END)
        self.info_text.insert(tk.END, f"Всего образцов: {count}\n\n")

        if count > 0:
            self.info_text.insert(tk.END, "Распределение по фигурам:\n")

            # Подсчет количества по каждой фигуре
            shape_counts = [0] * len(self.data_manager.shapes)
            for sample in self.data_manager.training_data:
                shape_counts[sample['label']] += 1

            for i, shape in enumerate(self.data_manager.shapes):
                if shape_counts[i] > 0:
                    self.info_text.insert(tk.END, f"{shape}: {shape_counts[i]}\n")

    def remove_sample(self):
        """Удаление образца из обучающей выборки"""
        try:
            index = int(self.sample_index_var.get())

            if self.data_manager.remove_sample(index):
                self.update_info()
                messagebox.showinfo("Успех", f"Образец {index} удален")
            else:
                messagebox.showwarning("Ошибка", "Неверный индекс образца")
        except ValueError:
            messagebox.showwarning("Ошибка", "Введите корректный индекс (число)")

    def view_sample(self):
        """Просмотр образца"""
        try:
            index = int(self.sample_index_var.get())

            sample = self.data_manager.get_sample(index)
            if sample:
                # Загрузка изображения на холст
                image_array = np.array(sample['image'])
                self.drawing_canvas.load_image(image_array)

                # Установка соответствующей фигуры в комбобокс
                self.shape_combo.current(sample['label'])

                messagebox.showinfo("Информация",
                                    f"Образец {index}: {self.data_manager.shapes[sample['label']]}")
            else:
                messagebox.showwarning("Ошибка", "Неверный индекс образца")
        except ValueError:
            messagebox.showwarning("Ошибка", "Введите корректный индекс (число)")


def main():
    """Основная функция запуска приложения"""
    root = tk.Tk()
    app = NeuralNetworkApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()