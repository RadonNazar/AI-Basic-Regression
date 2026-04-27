import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


FEATURE_INDEX = 2
FEATURE_NAME = 'BMI'


def print_section(title):
    print('\n' + '=' * 90)
    print(title)
    print('=' * 90)


def load_one_feature_diabetes_data():
    diabetes = load_diabetes()
    x = diabetes.data[:, FEATURE_INDEX].reshape(-1, 1)
    y = diabetes.target
    return x, y


def train_linear_regression(x_train, y_train):
    model = LinearRegression()
    model.fit(x_train, y_train)
    return model


def task_1(model, x_test, y_test):
    print_section('Завдання 1. Проста лінійна регресія')

    predictions = model.predict(x_test)
    comparison = pd.DataFrame({
        'Реальне значення': y_test[:10],
        'Передбачене значення': predictions[:10],
    })

    print(f'Використана ознака: {FEATURE_NAME} з індексом {FEATURE_INDEX}')
    print('\nПерші 10 реальних і передбачених значень:')
    print(comparison.round(2).to_string(index=False))

    return predictions


def task_2(model, x_train, x_test, y_train, y_test):
    print_section('Завдання 2. Візуалізація моделі')

    x_all = np.vstack([x_train, x_test])
    y_all = np.concatenate([y_train, y_test])
    sorted_indices = np.argsort(x_all.ravel())
    x_sorted = x_all[sorted_indices]
    regression_line = model.predict(x_sorted)

    plt.figure(figsize=(9, 6))
    plt.scatter(x_all, y_all, color='royalblue', alpha=0.7, label='Реальні значення')
    plt.plot(x_sorted, regression_line, color='crimson', linewidth=2.5, label='Пряма регресії')
    plt.title('Лінійна регресія для датасету Diabetes')
    plt.xlabel(f'Ознака {FEATURE_NAME}')
    plt.ylabel('Цільова змінна')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()

    print('Побудовано scatter-графік і пряму регресії.')


def task_3(y_test, predictions):
    print_section('Завдання 3. Метрики якості регресії')

    metrics = pd.DataFrame([
        {
            'Метрика': 'MAE',
            'Значення': mean_absolute_error(y_test, predictions),
        },
        {
            'Метрика': 'MSE',
            'Значення': mean_squared_error(y_test, predictions),
        },
        {
            'Метрика': 'R²',
            'Значення': r2_score(y_test, predictions),
        },
    ])

    print(metrics.round(4).to_string(index=False))
    return metrics


def gradient_descent_linear_regression(x_train, y_train, learning_rate=0.1, epochs=3000):
    x = x_train.ravel()
    y = y_train
    n = len(y)

    w = 0.0
    b = 0.0

    for _ in range(epochs):
        predictions = w * x + b
        errors = predictions - y

        dw = (2 / n) * np.dot(errors, x)
        db = (2 / n) * np.sum(errors)

        w -= learning_rate * dw
        b -= learning_rate * db

    return w, b


def task_4(x_train, x_test, y_train, y_test, linear_model, linear_predictions):
    print_section('Завдання 4. Gradient Descent')

    w, b = gradient_descent_linear_regression(x_train, y_train)
    gradient_predictions = w * x_test.ravel() + b

    gradient_mae = mean_absolute_error(y_test, gradient_predictions)
    linear_mae = mean_absolute_error(y_test, linear_predictions)

    results = pd.DataFrame([
        {
            'Модель': 'Gradient Descent',
            'w': w,
            'b': b,
            'MAE': gradient_mae,
        },
        {
            'Модель': 'LinearRegression',
            'w': linear_model.coef_[0],
            'b': linear_model.intercept_,
            'MAE': linear_mae,
        },
    ])

    print('Коефіцієнти та порівняння MAE:')
    print(results.round(4).to_string(index=False))


def main():
    x, y = load_one_feature_diabetes_data()
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
    )

    model = train_linear_regression(x_train, y_train)
    predictions = task_1(model, x_test, y_test)
    task_2(model, x_train, x_test, y_train, y_test)
    task_3(y_test, predictions)
    task_4(x_train, x_test, y_train, y_test, model, predictions)

    plt.show()


if __name__ == '__main__':
    main()
