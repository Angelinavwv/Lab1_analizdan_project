import matplotlib.pyplot as plt
import numpy as np
import math


# --- 1. ФУНКЦИИ ДЛЯ ПОДГОТОВКИ ДАННЫХ И СТАТИСТИЧЕСКОГО РЯДА ---

def load_data(filename="Moscow.txt"):
    """Считывает данные из файла и преобразует их в список целых чисел."""
    try:
        with open(filename, 'r') as f:
            data = [int(line.strip()) for line in f if line.strip()]
        return data
    except FileNotFoundError:
        print(f"Ошибка: Файл '{filename}' не найден. Убедитесь, что он загружен в тот же каталог.")
        return []


def build_frequency_series(data):
    """Строит статистический ряд распределения."""
    if not data:
        return [], 0, []

    N = len(data)

    # Сортировка данных
    data.sort()

    # Подсчет абсолютных частот
    frequency_map = {}
    for value in data:
        frequency_map[value] = frequency_map.get(value, 0) + 1

    # Формирование полного статистического ряда
    series = []
    accumulated_relative_frequency = 0.0

    # Сортировка по возрастанию варианты xi
    sorted_unique_values = sorted(frequency_map.keys())

    for xi in sorted_unique_values:
        mi = frequency_map[xi]
        pi = mi / N
        accumulated_relative_frequency += pi

        series.append({
            'xi': xi,  # Варианта (Возраст)
            'mi': mi,  # Абсолютная частота
            'pi': pi,  # Относительная частота (Wi)
            'sum_pi': accumulated_relative_frequency  # Накопленная отн. частота (F*(x))
        })

    return series, N, data


# --- 2. ФУНКЦИИ ДЛЯ РАСЧЕТА СТАТИСТИЧЕСКИХ ХАРАКТЕРИСТИК (Аналогично ЛР) ---

def calculate_mean(series, N):
    sum_x_m = sum(item['xi'] * item['mi'] for item in series)
    return sum_x_m / N


def calculate_dispersion(series, N, mean):
    sum_diff_sq_m = sum((item['xi'] - mean) ** 2 * item['mi'] for item in series)
    return sum_diff_sq_m / N


def calculate_std_dev(dispersion):
    return math.sqrt(dispersion)


def calculate_variation_coef(mean, std_dev):
    return (std_dev / mean) * 100


def get_mode(series):
    mode_item = max(series, key=lambda item: item['mi'])
    return mode_item['xi'], mode_item['mi']


def get_median(sorted_data, N):
    if N % 2 == 0:
        Me = (sorted_data[N // 2 - 1] + sorted_data[N // 2]) / 2
    else:
        Me = sorted_data[(N - 1) // 2]
    return Me


def get_extreme_values(series):
    unique_values = [item['xi'] for item in series]
    unique_values.sort()

    x_min = unique_values[0]
    x_max = unique_values[-1]
    R = x_max - x_min

    x_2_min = unique_values[1]
    x_2_max = unique_values[-2]

    return x_min, x_max, R, x_2_min, x_2_max


def calculate_moments(series, N, mean, std_dev, order):
    sum_norm_diff_power_m = sum(((item['xi'] - mean) / std_dev) ** order * item['mi'] for item in series)
    return sum_norm_diff_power_m / N


def calculate_skewness_kurtosis(series, N, mean, std_dev):
    A = calculate_moments(series, N, mean, std_dev, 3)
    E = calculate_moments(series, N, mean, std_dev, 4) - 3

    return A, E


# --- 3. ПРОВЕРКА ПРАВИЛА ТРЕХ СИГМ ---

def check_three_sigma(data, mean, std_dev, N):
    lower_bound = mean - 3 * std_dev
    upper_bound = mean + 3 * std_dev

    count_outside = 0
    for value in data:
        if value < lower_bound or value > upper_bound:
            count_outside += 1

    percent_inside = (N - count_outside) / N * 100
    is_normal_by_sigma = percent_inside >= 99.73

    return lower_bound, upper_bound, count_outside, percent_inside, is_normal_by_sigma


# =================================================================
#                         ВЫПОЛНЕНИЕ И ВЫВОД РЕЗУЛЬТАТОВ
# =================================================================

# 1. Загрузка и обработка данных
data = load_data('Moscow.txt')
series, N, sorted_data = build_frequency_series(data)

if N == 0:
    # Завершение, если данные не загружены
    exit()

# 2. Расчет всех характеристик
mean_x = calculate_mean(series, N)
D = calculate_dispersion(series, N, mean_x)
sigma = calculate_std_dev(D)
V = calculate_variation_coef(mean_x, sigma)

Mo, Mo_freq = get_mode(series)
Me = get_median(sorted_data, N)

x_min, x_max, R, x_2_min, x_2_max = get_extreme_values(series)

A, E = calculate_skewness_kurtosis(series, N, mean_x, sigma)

# 3. Проверка правила трех сигм
lower_sigma, upper_sigma, outside_count, percent_inside, is_normal_by_sigma = \
    check_three_sigma(data, mean_x, sigma, N)

# 4. ВЫВОД ТАБЛИЦЫ ХАРАКТЕРИСТИК
print(
    "------------------------------------------------------------------------------------------------------------------------------------")
print("                                  РЕЗУЛЬТАТЫ РАСЧЕТА СТАТИСТИЧЕСКИХ ХАРАКТЕРИСТИК")
print(
    "------------------------------------------------------------------------------------------------------------------------------------")
print(f"| {'Характеристика':<35} | {'Формула':<50} | {'Значение':<10} |")
print(
    "------------------------------------------------------------------------------------------------------------------------------------")
print(f"| {'Объем выборки (N)':<35} | {'-':<50} | {N:<10} |")
print(f"| {'Средняя (выборочное среднее)':<35} | {'1/N * SUM(xi * mi)':<50} | {mean_x:<10.4f} |")
print(f"| {'Дисперсия':<35} | {'1/N * SUM((xi - x_ср)^2 * mi)':<50} | {D:<10.4f} |")
print(f"| {'СКО':<35} | {'SQRT(D)':<50} | {sigma:<10.4f} |")
print(f"| {'Коэффициент вариации':<35} | {'(sigma / x_ср) * 100%':<50} | {V:<10.2f}% |")
print(f"| {'Мода (Mo)':<35} | {'max(mi)':<50} | {Mo:<10} |")
print(f"| {'Частота Моды':<35} | {'m(Mo)':<50} | {Mo_freq:<10} |")
print(f"| {'Медиана (Me)':<35} | {'(x_N/2 + x_N/2+1)/2 (для четного N)':<50} | {Me:<10.0f} |")
print(f"| {'Мин. значение':<35} | {'x_min':<50} | {x_min:<10} |")
print(f"| {'Макс. значение':<35} | {'x_max':<50} | {x_max:<10} |")
print(f"| {'Размах':<35} | {'x_max - x_min':<50} | {R:<10} |")
print(f"| {'Наименьшее второе значение':<35} | {'x_2_min (по уникальным)':<50} | {x_2_min:<10} |")
print(f"| {'Наибольшее второе значение':<35} | {'x_2_max (по уникальным)':<50} | {x_2_max:<10} |")
print(f"| {'Асимметрия (A)':<35} | {'(1/N) * SUM(((xi - x_ср)/sigma)^3 * mi)':<50} | {A:<10.4f} |")
print(f"| {'Эксцесс (E)':<35} | {'(1/N) * SUM(((xi - x_ср)/sigma)^4 * mi) - 3':<50} | {E:<10.4f} |")
print(
    "------------------------------------------------------------------------------------------------------------------------------------\n")

# 5. ВЫВОД ПРОВЕРКИ ПРАВИЛА ТРЕХ СИГМ И ОБЩЕГО ВЫВОДА
print("----------------------------------------------------------------")
print("✔️ ПРОВЕРКА ПРАВИЛА ТРЕХ СИГМ И ОБЩИЙ ВЫВОД")
print("----------------------------------------------------------------")
print(f"1. Расчет границ интервала 3σ:")
print(f"   Интервал (x̄ ± 3σ): ({lower_sigma:.4f}; {upper_sigma:.4f})")
print("-" * 64)
print(f"2. Анализ данных:")
print(f"   Процент значений внутри интервала: {percent_inside:.2f}%")
print(f"   Требуемый % для нормального распределения: 99.73%")
print("-" * 64)

# Общий вывод
print("3. Общий вывод о нормальном распределении:")
if not is_normal_by_sigma:
    print(f"   Случайная величина «Возраст» НЕ ПОДЧИНЯЕТСЯ нормальному закону распределения.")
    print(f"   Причины:")
    print(f"     - Процент в интервале 3σ ({percent_inside:.2f}%) значительно меньше требуемого.")
    print(f"     - Коэффициент эксцесса (E={E:.4f}) сильно отклоняется от 0.")
else:
    print(f"   Случайная величина «Возраст» ПОДЧИНЯЕТСЯ нормальному закону распределения.")
print("----------------------------------------------------------------\n")

# --- 6. ПОСТРОЕНИЕ ГРАФИКОВ ---

xi_values = [item['xi'] for item in series]
pi_values = [item['pi'] for item in series]
sum_pi_values = [item['sum_pi'] for item in series]

# 6.1. Полигон относительных частот (Wi) (По оси Y - относительные частоты)
plt.figure(figsize=(12, 6))
plt.plot(xi_values, pi_values, marker='o', linestyle='-', color='darkgreen')
plt.title('Полигон относительных частот (Wi)')
plt.xlabel('Возраст ($x_i$)')
plt.ylabel('Относительная частота ($W_i$)', rotation=0, ha='right')
plt.grid(True, linestyle='--', alpha=0.7)
plt.xticks(np.arange(min(xi_values), max(xi_values) + 1, 5))
plt.show()

# 6.2. Эмпирическая функция распределения F*(x) (Стиль как на картинке 3d5286.jpg)
# Используем step для ступенчатой функции
plt.figure(figsize=(10, 5))

# Данные для ступенчатого графика:
# F_x_plot: значения F*(x) [0, p1, p1+p2, ...]
F_x_plot = [0] + sum_pi_values
# F_xi_plot: точки, в которых F*(x) меняет значение [x_min-1, x1, x2, ...]
F_xi_plot = [xi_values[0] - 1] + xi_values

# Построение ступенчатой линии
plt.step(F_xi_plot, F_x_plot, where='post', color='#FFA500', linewidth=3)  # Оранжевая линия
# Добавление точек (xi, F*(xi))
plt.scatter(xi_values, sum_pi_values, color='black', marker='o', s=50, zorder=5)  # Черные точки

# Оформление осей и заголовка
plt.title('Эмпирическая функция распределения $F^*(x)$', fontsize=14)
plt.xlabel('$x$ (Возраст)', fontsize=12)
plt.ylabel('$F^*(x)$', rotation=0, ha='right', fontsize=12)

# Настройка осей для соответствия картинке
plt.ylim(0, 1.05)
plt.xlim(10, 75)
plt.yticks(np.arange(0, 1.1, 0.1), fontsize=10)
plt.xticks(np.arange(10, 75, 5), fontsize=10)

plt.grid(True, linestyle=':', alpha=0.7)
plt.show()