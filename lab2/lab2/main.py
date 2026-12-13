import numpy as np
import matplotlib.pyplot as plt
import time


# ЧАСТИНА I: Дискретне перетворення Фур'є

# 1. Підпрограма для обчислення одного (m-го) члена ряду Фур'є
def dft_term(f_m, k, m, N):
    """
    Повертає дійсну (A_km) та уявну (B_km) частини для одного доданка ДПФ.
    Використовується тригонометрична форма: C_k = A_k + j B_k.
    """
    angle = 2 * np.pi * k * m / N
    A_km = f_m * np.cos(angle)
    B_km = -f_m * np.sin(angle)  # Мінус згідно формули Ейлера exp(-jx) = cos(x) - j*sin(x)
    return A_km, B_km


# 2. Підпрограма для обчислення коефіцієнта Фур'є C_k як суми ряду
def dft_coeff(f_signal, k):
    """
    Обчислює k-й коефіцієнт ДПФ для вхідного сигналу f_signal.
    Повертає C_k, а також кількість операцій додавання і множення.
    """
    N = len(f_signal)
    A_k, B_k = 0.0, 0.0
    additions, multiplications = 0, 0

    for m in range(N):
        A_km, B_km = dft_term(f_signal[m], k, m, N)
        A_k += A_km
        B_k += B_km
        # Підрахунок операцій (приблизно для аналізу алгоритму):
        # 1 множення для кута, 2 для амплітуди. Додавання для накопичення суми.
        multiplications += 3
        additions += 2

    C_k = complex(A_k, B_k) / N
    return C_k, additions, multiplications


# 4. Головна програма для обчислення всього ДПФ
def compute_dft(f_signal):
    """Виконує ДПФ для всього масиву з оцінкою часу."""
    N = len(f_signal)
    C = np.zeros(N, dtype=complex)
    total_adds = 0
    total_mults = 0

    start_time = time.perf_counter()
    for k in range(N):
        C_k, adds, mults = dft_coeff(f_signal, k)
        C[k] = C_k
        total_adds += adds
        total_mults += mults
    end_time = time.perf_counter()

    execution_time = end_time - start_time
    return C, execution_time, total_adds, total_mults


# ЧАСТИНА II та III: Аналіз 8-точкового сигналу

def reconstruct(C, t):
    N = len(C)
    s = np.zeros_like(t, dtype=float)
    for k in range(-(N // 2) + 1, N // 2):          # k = -3..3
        s += (C[k % N] * np.exp(2j * np.pi * k * t / N)).real
    s += (C[N // 2] * np.cos(np.pi * t)).real        # k = 4
    return s

def part2_and_3():
    # 1. Формування вхідного сигналу з двійкового коду числа 116 (01110100)
    # n=20 (парний) -> 8-й розряд 0
    s_n = np.array([0, 1, 1, 1, 0, 1, 0, 0])
    N8 = len(s_n)

    # 2. Обчислення комплексних коефіцієнтів C_n, модулів та аргументів
    C_n, _, _, _ = compute_dft(s_n)

    amplitudes = np.abs(C_n)
    phases = np.angle(C_n)

    print("\n--- Частина II: 8-точковий сигнал ---")
    print(f"Вхідні відліки s(nT): {s_n}")
    for i in range(N8):
        print(
            f"C_{i} = {C_n[i].real:5.2f} + j*{C_n[i].imag:5.2f} | Модуль: {amplitudes[i]:5.2f} | Фаза: {phases[i]:5.2f} рад")

    # Побудова графіка відтвореного аналогового сигналу
    t_continuous = np.linspace(0, 2 * 8, 500)
    s_t_real = reconstruct(C_n, t_continuous)

    print("s(0) =", reconstruct(C_n, np.array([0.0]))[0])
    print("s(1) =", reconstruct(C_n, np.array([1.0]))[0])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t_continuous, s_t_real, label='Відтворений аналоговий сигнал $s(t)$', color='blue')
    ax.stem(range(N8), s_n, linefmt='r--', markerfmt='ro', basefmt='k-', label=r'Дискретні відліки $s(nT_\delta)$')
    ax.set_title("Частина II: Відновлення аналогового сигналу")
    ax.set_xlabel("Час, t")
    ax.set_ylabel("Амплітуда")
    ax.grid(True)
    ax.legend(loc='upper right')
    plt.show()

    # Частина III: Обернене ДПФ (ОДПФ)
    print("\n--- Частина III: Обернене ДПФ ---")
    s_reconstructed = np.zeros(N8, dtype=complex)
    for n in range(N8):
        val = 0j
        for k in range(N8):
            val += C_n[k] * np.exp(1j * 2 * np.pi * k * n / N8)
        s_reconstructed[n] = val

    print(f"Відновлені значення відліків s(nT) (дійсні частини): {np.round(s_reconstructed.real).astype(int)}")


def main():
    # Завдання 1:
    N = 30
    np.random.seed(42)
    f_signal = np.random.uniform(0, 10, N)  # Генерація довільного вхідного вектора

    print(f"--- Частина I: ДПФ для N={N} ---")
    C, exec_time, adds, mults = compute_dft(f_signal)

    amplitudes = np.abs(C)
    phases = np.angle(C)

    # Вхідний вектор
    print(f"\nВхідний вектор f (N={N}):")
    print(f"f = {np.round(f_signal, 3)}")

    # Коефіцієнти ДПФ
    print("\nКоефіцієнти ДПФ:")
    for k in range(N):
        print(f"C_{k} = {C[k].real:8.4f} + j*{C[k].imag:8.4f} | "
              f"Модуль: {amplitudes[k]:7.4f} | Фаза: {phases[k]:5.2f} рад")

    # 5. Оцінка показників
    print(f"\nЧас обчислення ДПФ: {exec_time:.6f} секунд")
    print(f"Кількість операцій додавання: {adds}")
    print(f"Кількість операцій множення: {mults}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    ax1.stem(range(N), amplitudes, basefmt="b-")
    ax1.set_title(f"Спектр амплітуд (N={N})")
    ax1.set_xlabel("Гармоніка (k)")
    ax1.set_ylabel("|C_k|")
    ax1.grid(True)

    ax2.stem(range(N), phases, basefmt="b-")
    ax2.set_title(f"Спектр фаз (N={N})")
    ax2.set_xlabel("Гармоніка (k)")
    ax2.set_ylabel("Аргумент (рад)")
    ax2.grid(True)

    plt.tight_layout()
    plt.show()

    # Виконання Частини II та III
    part2_and_3()


if __name__ == "__main__":
    main()