# Практичні завдання: базова регресія

Усі 4 завдання виконані в одному Python-файлі:

```bash
basic_regression_homework.py
```

## Запуск

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python basic_regression_homework.py
```

## Що реалізовано

- проста лінійна регресія на датасеті `diabetes`;
- порівняння перших 10 реальних і передбачених значень;
- scatter-графік з прямою регресії;
- метрики `MAE`, `MSE`, `R²`;
- власна реалізація gradient descent і порівняння з `LinearRegression`.
