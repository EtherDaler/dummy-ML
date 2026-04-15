# ML — учебные реализации и ноутбуки

Репозиторий с **собственными реализациями** алгоритмов на NumPy (регрессии, деревья, бустинг, PCA) и **Jupyter-ноутбуками** с экспериментами на открытых датасетах. Запуск ноутбуков и скриптов лучше выполнять **из корня проекта**, чтобы импорты вида `from regression...` и `from trees...` работали без правки `PYTHONPATH`.

---

## Структура проекта

| Путь | Содержание |
|------|----------------|
| **`regression/`** | Линейная и логистическая регрессия, оптимизаторы (SGD, Adam и др.), функции потерь и регуляризация (`regression.py`, `optimizer.py`, `utils.py`). |
| **`trees/`** | Решающее дерево (`decision_tree.py`), случайный лес (`random_forest.py`), градиентный бустинг с потерей Хьюбера (`boosting.py`), вспомогательные критерии и метрики (`utils.py`). |
| **`pca/`** | Класс `PCA` — собственные векторы ковариационной матрицы (`pca.py`). |
| **`data/`** | CSV-данные для примеров (см. таблицу ниже). |
| **`stacking.ipynb`** | Полный пайплайн: Telco Churn, EDA, предобработка, **stacking** (лес + бустинг + лог- и линейная регрессии + мета-логрег по OOF). |

---

## Ноутбуки

| Файл | Описание |
|------|----------|
| **`stacking.ipynb`** | Классификация оттока на [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): загрузка `data/telecom/...`, графики EDA, кодирование признаков, `StandardScaler` для непрерывных полей, train/test, stacking с `KFold` OOF и метриками на тесте. |
| **`regression/linear.ipynb`** | Эксперименты с линейной регрессией (настройки под датасеты из `data/`). |
| **`regression/logreg.ipynb`** | Логистическая регрессия. |
| **`trees/notebook.ipynb`** | Деревья и лес на учебных задачах. |

---

## Данные (`data/`)

| Путь | Назначение |
|------|------------|
| `telecom/WA_Fn-UseC_-Telco-Customer-Churn.csv` | Отток телеком-клиентов (`stacking.ipynb`). |
| `diabete/diabetes.csv` | Регрессия (диабет). |
| `life_expectancy/Life Expectancy Data.csv` | Регрессия (ожидаемая продолжительность жизни). |
| `wine_ds/winequality-white.csv`, `wine_ds/winequality-red.csv` | Качество вина — используется в **`trees/main.py`** (пример случайного леса для регрессии). |

---

## Скрипты

| Файл | Назначение |
|------|------------|
| **`trees/main.py`** | Загрузка Wine Quality, разбиение train/val/test, обучение `RandomForest` в режиме регрессии, отчёт по метрикам. Запуск из каталога `trees/`: `python main.py`. |

---

## Зависимости

Основные: **Python 3.10+**, **NumPy**, **pandas**, **scikit-learn** (метрики, `StandardScaler`, `train_test_split`, `KFold`), **matplotlib** (графики в ноутбуках). Удобно использовать виртуальное окружение и `jupyter` / `ipykernel` для ноутбуков.

Пример установки минимального набора:

```bash
pip install numpy pandas scikit-learn matplotlib jupyter
```

---

## Импорты в коде

- Модули рассчитаны на запуск **из корня репозитория** (например, `python -m` или Jupyter с рабочей директорией `ML/`).
- В ноутбуках `from trees.utils import ...` перекрывает `confusion_matrix` из `sklearn.metrics`; при необходимости матрицу ошибок sklearn импортируйте с алиасом (как в `stacking.ipynb`).
