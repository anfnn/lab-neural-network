"""
Реализация многослойного персептрона с обратным распространением ошибки
Строго по требованиям лабораторной работы
"""

import numpy as np


class NeuralNetwork:
    """Класс нейронной сети с одним скрытым слоем"""

    def __init__(self, input_size, hidden_size, output_size):
        """
        Инициализация нейронной сети

        Args:
            input_size: количество входных нейронов
            hidden_size: количество нейронов в скрытом слое
            output_size: количество выходных нейронов
        """
        # Инициализация весов с улучшенным методом
        limit1 = np.sqrt(2.0 / input_size)
        self.weights1 = np.random.randn(input_size, hidden_size) * limit1

        limit2 = np.sqrt(2.0 / hidden_size)
        self.weights2 = np.random.randn(hidden_size, output_size) * limit2

        # Инициализация смещений
        self.bias1 = np.zeros((1, hidden_size))
        self.bias2 = np.zeros((1, output_size))

        # Сохранение размеров слоев
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Флаг обучения
        self.trained = False

    def sigmoid(self, x):
        """Сигмоидная функция активации"""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def sigmoid_derivative(self, x):
        """Производная сигмоидной функции"""
        return x * (1 - x)

    def relu(self, x):
        """Функция активации ReLU"""
        return np.maximum(0, x)

    def relu_derivative(self, x):
        """Производная ReLU"""
        return (x > 0).astype(float)

    def forward(self, X):
        """
        Прямое распространение сигнала
        """
        # Скрытый слой с ReLU
        self.hidden_input = np.dot(X, self.weights1) + self.bias1
        self.hidden_output = self.relu(self.hidden_input)

        # Выходной слой с сигмоидой
        self.final_input = np.dot(self.hidden_output, self.weights2) + self.bias2
        self.final_output = self.sigmoid(self.final_input)

        return self.final_output

    def backward(self, X, y, output, learning_rate=0.1):
        """
        Обратное распространение ошибки
        """
        # Коэффициент L2-регуляризации
        l2_lambda = 0.001

        # Ошибка выходного слоя
        output_error = y - output
        output_delta = output_error * self.sigmoid_derivative(output)

        # Ошибка скрытого слоя
        hidden_error = output_delta.dot(self.weights2.T)
        hidden_delta = hidden_error * self.relu_derivative(self.hidden_output)

        # Обновление весов с регуляризацией
        self.weights2 += (self.hidden_output.T.dot(output_delta) * learning_rate -
                          l2_lambda * self.weights2 * learning_rate)
        self.bias2 += np.sum(output_delta, axis=0, keepdims=True) * learning_rate

        self.weights1 += (X.T.dot(hidden_delta) * learning_rate -
                          l2_lambda * self.weights1 * learning_rate)
        self.bias1 += np.sum(hidden_delta, axis=0, keepdims=True) * learning_rate

    def train(self, X, y, epochs=2000, learning_rate=0.01):
        """
        Обучение нейронной сети
        """
        print(f"Начало обучения на {len(X)} образцах...")

        for epoch in range(epochs):
            # Прямое распространение
            output = self.forward(X)

            # Обратное распространение
            self.backward(X, y, output, learning_rate)

            # Адаптивная скорость обучения
            if epoch > 1000:
                learning_rate = 0.005
            if epoch > 1500:
                learning_rate = 0.001

            # Вывод прогресса
            if epoch % 200 == 0:
                mse = np.mean(np.square(y - output))

                # Вычисление точности
                predictions = np.argmax(output, axis=1)
                true_labels = np.argmax(y, axis=1)
                accuracy = np.mean(predictions == true_labels) * 100

                print(f"Эпоха {epoch}, Ошибка: {mse:.6f}, Точность: {accuracy:.2f}%")

        # Финальная точность
        final_output = self.forward(X)
        predictions = np.argmax(final_output, axis=1)
        true_labels = np.argmax(y, axis=1)
        final_accuracy = np.mean(predictions == true_labels) * 100

        print(f"\nОбучение завершено! Финальная точность: {final_accuracy:.2f}%")
        self.trained = True

    def predict(self, X):
        """
        Предсказание для новых данных
        """
        output = self.forward(X)
        return output