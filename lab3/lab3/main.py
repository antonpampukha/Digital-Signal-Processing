import numpy as np
import time


# 1. ДПФ із Лабораторної роботи №2
def compute_dft(f_signal):
    N = len(f_signal)
    C = np.zeros(N, dtype=complex)
    adds = 0
    mults = 0

    start_time = time.perf_counter()
    for k in range(N):
        A_k, B_k = 0.0, 0.0
        for m in range(N):
            angle = 2 * np.pi * k * m / N
            A_k += f_signal[m] * np.cos(angle)
            B_k += -f_signal[m] * np.sin(angle)
            # 1 множення для кута, 2 для тригонометричних складових
            mults += 3
            # 2 додавання для накопичення дійсної та уявної частин
            adds += 2
        C[k] = complex(A_k, B_k)
    exec_time = time.perf_counter() - start_time

    return C, exec_time, adds, mults


# 2. ШПФ (Алгоритм Кулі–Тьюкі, Radix-2)
def fft_recursive(x, stats):
    """
    Рекурсивна реалізація ШПФ за основою 2.
    stats = [adds, mults] — список для підрахунку дійсних операцій.
    """
    N = len(x)
    if N <= 1:
        return x

    # Розділення на парні та непарні індекси
    even = fft_recursive(x[0::2], stats)
    odd = fft_recursive(x[1::2], stats)

    result = np.zeros(N, dtype=complex)
    for k in range(N // 2):
        # Обчислення поворотного множника W_N^k = exp(-j * 2*pi*k / N)
        angle = -2 * np.pi * k / N
        w = complex(np.cos(angle), np.sin(angle))

        # Операція "метелик" (Butterfly):
        # t = w * odd[k] -> 1 комплексне множення (4 дійсних множення + 2 дійсних додавання)
        t = w * odd[k]

        # result[k] = even[k] + t -> 1 комплексне додавання (2 дійсних додавання)
        # result[k + N//2] = even[k] - t -> 1 комплексне віднімання/додавання (2 дійсних додавання)
        result[k] = even[k] + t
        result[k + N // 2] = even[k] - t

        # Підрахунок еквівалентних дійсних операцій для чесного порівняння з ДПФ:
        stats[1] += 4  # дійсні множення
        stats[0] += 6  # дійсні додавання/віднімання

    return result


def compute_fft(f_signal):
    """Обгортка для запуску ШПФ із заміром часу та перевіркою степеня двійки."""
    N = len(f_signal)
    # Якщо N не є степенем двійки, доповнюємо нулями (zero-padding)
    next_pow2 = 1 << (N - 1).bit_length()
    if N != next_pow2:
        padded_signal = np.pad(f_signal, (0, next_pow2 - N), mode='constant')
    else:
        padded_signal = np.array(f_signal, dtype=complex)

    stats = [0, 0]  # [adds, mults]
    start_time = time.perf_counter()
    C = fft_recursive(padded_signal, stats)
    exec_time = time.perf_counter() - start_time

    return C, exec_time, stats[0], stats[1], len(padded_signal)


# 3. Порівняння на даних із ЛР №2 (варіант n=20)
def compare_algorithms(name, signal):
    print(f"\n{'=' * 65}")
    print(f"ТЕСТ: {name} (вихідна довжина N = {len(signal)})")
    print(f"{'=' * 65}")

    # Запуск ДПФ
    C_dft, t_dft, adds_dft, mults_dft = compute_dft(signal)

    # Запуск власного ШПФ
    C_fft, t_fft, adds_fft, mults_fft, N_fft = compute_fft(signal)

    # Перевірка точності відносно еталонного numpy.fft.fft
    ref_fft = np.fft.fft(signal if len(signal) == N_fft else np.pad(signal, (0, N_fft - len(signal))))
    max_diff = np.max(np.abs(C_fft - ref_fft))

    print(f"Максимальна похибка ШПФ відносно numpy.fft: {max_diff:.2e}")
    if len(signal) != N_fft:
        print(f"Примітка: для ШПФ масив доповнено нулями до N = {N_fft} (2^k).")

    print(f"\n{'Показник':<28} | {'ДПФ (ЛР №2)':<15} | {'ШПФ (ЛР №3)':<15}")
    print("-" * 65)
    print(f"{'Час виконання (сек)':<28} | {t_dft:<15.6f} | {t_fft:<15.6f}")
    print(f"{'Кількість додавань':<28} | {adds_dft:<15} | {adds_fft:<15}")
    print(f"{'Кількість множень':<28} | {mults_dft:<15} | {mults_fft:<15}")
    print(f"{'Всього операцій':<28} | {adds_dft + mults_dft:<15} | {adds_fft + mults_fft:<15}")

    print(f"Виграш за кількістю додавань: у {adds_dft / adds_fft:.2f} раза")
    print(f"Виграш за кількістю множень:  у {mults_dft / mults_fft:.2f} раза")
    print(f"Виграш за часом виконання:    у {t_dft / t_fft:.2f} раза")


def main():
    # Дані 1: 8-точковий сигнал із Частини II ЛР №2 (число 116 -> 01110100)
    signal_part2 = np.array([0, 1, 1, 1, 0, 1, 0, 0], dtype=float)
    compare_algorithms("Частина II ЛР №2 (двійковий сигнал, N=8)", signal_part2)

    # Дані 2: Випадковий вектор із Частини I ЛР №2 (N = 10 + 20 = 30)
    np.random.seed(42)
    signal_part1 = np.random.uniform(0, 10, 30)
    compare_algorithms("Частина I ЛР №2 (випадковий вектор, N=30 -> 32)", signal_part1)

    # Дані 3: Додатковий тест для більшої вибірки (N = 512), щоб наочно показати виграш у часі
    signal_large = np.random.uniform(0, 10, 512)
    compare_algorithms("Масштабування (N = 512)", signal_large)


if __name__ == "__main__":
    main()
