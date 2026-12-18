#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 4. Кейс hh.ru «Семантический подбор резюме и вакансий» — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-04 и правилами использования генеративного ИИ
(docs/ai-verification.md).

Запуск:  python dz04-semantic-matching-starter.py --variant N
Данные:  python scripts/generate_data.py --variant N --only embeddings
         (из корня репозитория). Для отладки заготовка использует встроенный
         генератор кластерных псевдо-эмбеддингов с тем же seed; итоговые
         замеры и recall@k в отчёте — на данных своего варианта.
"""
from __future__ import annotations

import argparse
import math
import random
import statistics
import time
import csv
import json
from pathlib import Path
import matplotlib.pyplot as plt

Vector = list[float]

# ---------------------------------------------------------------------------
# 0. Параметры и отладочные данные: кластерные псевдо-эмбеддинги «профессий»
# ---------------------------------------------------------------------------

DIM = 24                 # размерность векторов (в данных варианта: 16–32)
N_CLUSTERS = 8           # число кластеров-«профессий»
K = 10                   # k ближайших вакансий для каждого резюме
M_BITS = [4, 8, 12, 16]  # число гиперплоскостей (бит подписи) для сравнения
REPEATS = 5              # повторов на замер (методика — docs/reproducibility.md)


def make_clustered_vectors(rng: random.Random, count: int, dim: int = DIM,
                           n_clusters: int = N_CLUSTERS) -> list[Vector]:
    """Отладочные псевдо-эмбеддинги: центр случайной «профессии» + гауссов шум."""
    centers = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(n_clusters)]
    vectors: list[Vector] = []
    for _ in range(count):
        center = centers[rng.randrange(n_clusters)]
        vectors.append([x + rng.gauss(0.0, 0.35) for x in center])
    return vectors


# ---------------------------------------------------------------------------
# 1. Точный поиск: косинусная близость и линейный скан
#    (векторные операции можно ускорить numpy, логика поиска — собственная)
# ---------------------------------------------------------------------------


def cosine_similarity(u: Vector, v: Vector) -> float:
    """Косинусная близость ненулевых векторов u и v. Сложность: O(d), d - размерность вектора"""
    dot = math.fsum(x * y for x, y in zip(u, v))
    norm_u = math.sqrt(math.fsum(x * x for x in u))
    norm_v = math.sqrt(math.fsum(y * y for y in v))

    return dot / (norm_u * norm_v)


def exact_top_k(query: Vector, base: list[Vector], k: int) -> list[int]:
    """Линейный скан: индексы k ближайших к query векторов base.

    Порядок — по убыванию косинусной близости; при равенстве — меньший индекс.
    Если k больше размера базы — вернуть все индексы.
    Сложность вычисления близости — O(Nd), сортировки — O(N log N).
    Общая сложность — O(Nd + N log N)..
    """
    if k <= 0:
        return []
    scores = []
    for i, vector in enumerate(base):
        similarity = cosine_similarity(query, vector)
        scores.append((similarity, i))
    scores.sort(key=lambda item: (-item[0], item[1]))
    return [index for _, index in scores[:k]]


# ---------------------------------------------------------------------------
# 2. Ускорение: LSH-подпись случайными гиперплоскостями
#    + собственная хеш-таблица бакетов (по образцу ЛР 8)
# ---------------------------------------------------------------------------


def random_hyperplanes(m: int, dim: int, rng: random.Random) -> list[Vector]:
    """m случайных гиперплоскостей: нормали размерности dim (гауссовы координаты)."""
    return [
        [rng.gauss(0.0, 1.0) for _ in range(dim)]
        for _ in range(m)
    ]


def lsh_signature(v: Vector, planes: list[Vector]) -> int:
    """LSH-подпись вектора: целое из m бит.

    Бит i равен 1, если скалярное произведение v с i-й гиперплоскостью
    неотрицательно, иначе 0. Подпись не зависит от масштаба вектора.
    """
    signature = 0
    for i, plane in enumerate(planes):
        dot = sum(x * y for x, y in zip(v, plane))
        if dot >= 0:
            signature |= 1 << i
    return signature


class BucketHashTable:
    """Хеш-таблица «подпись -> список индексов векторов», метод цепочек.

    Собственная реализация по образцу ЛР 8. Использовать готовые
    ассоциативные контейнеры (dict и т. п.) для хранения бакетов запрещено —
    dict допустим только как эталон в self_check().
    """

    def __init__(self, n_slots: int = 1024) -> None:
        # Каждый слот — цепочка пар (подпись, список индексов).
        self._slots: list[list[tuple[int, list[int]]]] = [[] for _ in range(n_slots)]

    def _slot_index(self, signature: int) -> int:
        """Номер слота для подписи (хеш-функция). Сложность: O(1)."""
        return signature % len(self._slots)

    def add(self, signature: int, index: int) -> None:
        """Добавить индекс вектора в бакет его подписи. Сложность: O(1).
        В худшем случае — O(B), где B — количество различных подписей в таблице."""
        slot = self._slots[self._slot_index(signature)]
        for stored_signature, indices in slot:
            if stored_signature == signature:
                indices.append(index)
                return
        slot.append((signature, [index]))

    def get(self, signature: int) -> list[int]:
        """Список индексов бакета подписи; пустой список, если бакета нет."""
        slot = self._slots[self._slot_index(signature)]
        for stored_signature, indices in slot:
            if stored_signature == signature:
                return indices
        return []


def lsh_top_k(query: Vector, base: list[Vector], k: int,
              planes: list[Vector], table: BucketHashTable) -> list[int]:
    """Приближённый поиск: кандидаты — бакет подписи запроса, далее точный отбор.

    Если кандидатов меньше k — вернуть всех найденных (recall@k это учтёт).
    Сложность запроса: O(md + Cd + C log C), где C — количество кандидатов в бакете.
    """
    signature = lsh_signature(query, planes)
    candidates = table.get(signature)
    candidate_vectors = [base[i] for i in candidates]
    local_indices = exact_top_k(query, candidate_vectors, k)
    return [candidates[i] for i in local_indices]


def recall_at_k(exact_ids: list[int], approx_ids: list[int]) -> float:
    """Доля точных top-k ответов, найденных приближённым поиском (0.0–1.0)."""
    if not exact_ids:
        return 1.0
    intersection = set(exact_ids) & set(approx_ids)
    return len(intersection) / len(exact_ids)


# ---------------------------------------------------------------------------
# 3. Репрезентативные тесты и сверка с эталоном (шаги 1–3 методики верификации)
# ---------------------------------------------------------------------------


def _reference_cosine(u: Vector, v: Vector) -> float:
    """Эталон из стандартной библиотеки: косинус через math.fsum и math.sqrt."""
    dot = math.fsum(x * y for x, y in zip(u, v))
    norm_u = math.sqrt(math.fsum(x * x for x in u))
    norm_v = math.sqrt(math.fsum(y * y for y in v))
    return dot / (norm_u * norm_v)


def _reference_top_k(query: Vector, base: list[Vector], k: int) -> list[int]:
    """Эталон точного поиска: sorted() по убыванию косинуса, при равенстве — индекс."""
    order = sorted(range(len(base)),
                   key=lambda i: (-_reference_cosine(query, base[i]), i))
    return order[:k]


def self_check() -> None:
    """Граничные и типовые случаи + сверка с эталонами из стандартной библиотеки."""
    # --- косинусная близость: сонаправленные, ортогональные, противоположные ---
    assert math.isclose(cosine_similarity([1.0, 0.0], [2.0, 0.0]), 1.0)
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 3.0]), 0.0,
                        abs_tol=1e-12)
    assert math.isclose(cosine_similarity([1.0, 2.0], [-1.0, -2.0]), -1.0)

    # --- точный поиск: граничные случаи ---
    assert exact_top_k([1.0, 0.0], [[5.0, 0.0]], 1) == [0]          # база из одного
    assert exact_top_k([1.0, 0.0], [[1.0, 1.0], [1.0, 0.1]], 5) == [1, 0]  # k > базы

    # --- точный поиск: сверка с эталоном sorted()+math на случайных входах ---
    rng = random.Random(0)
    for _ in range(200):
        base = [[rng.gauss(0.0, 1.0) for _ in range(5)]
                for _ in range(rng.randint(1, 40))]
        query = [rng.gauss(0.0, 1.0) for _ in range(5)]
        k = rng.randint(1, len(base) + 2)
        assert exact_top_k(query, base, k) == _reference_top_k(query, base, k)

    # --- LSH-подпись: диапазон и инвариантность к масштабу ---
    planes = random_hyperplanes(6, 5, random.Random(2))
    assert len(planes) == 6 and all(len(p) == 5 for p in planes)
    vec = [0.5, -1.0, 2.0, 0.1, -0.3]
    sig = lsh_signature(vec, planes)
    assert 0 <= sig < 2 ** 6
    assert lsh_signature([2.0 * x for x in vec], planes) == sig

    # --- собственная хеш-таблица против эталона dict (мало слотов => коллизии) ---
    table = BucketHashTable(n_slots=8)
    reference: dict[int, list[int]] = {}
    rng = random.Random(1)
    for idx in range(300):
        signature = rng.randrange(64)
        table.add(signature, idx)
        reference.setdefault(signature, []).append(idx)
    for signature in range(64):
        assert table.get(signature) == reference.get(signature, [])

    # --- recall@k: полное совпадение, пустое пересечение, половина ---
    assert recall_at_k([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert recall_at_k([1, 2, 3, 4], [5, 6, 7, 8]) == 0.0
    assert recall_at_k([1, 2, 3, 4], [1, 2, 9, 9]) == 0.5
    print("self_check: OK")


def lsh_self_check() -> None:
    base = [
        [1.0, 0.0],
        [2.0, 0.0],
        [-1.0, 0.0]
    ]
    planes = [[1.0, 0.0]]
    table = BucketHashTable()
    for i, vector in enumerate(base):
        table.add(lsh_signature(vector, planes), i)

    # Несколько кандидатов с одинаковой близостью
    assert lsh_top_k([1.0, 0.0], base, 2, planes, table) == [0, 1]

    # Кандидатов меньше k
    assert lsh_top_k([1.0, 0.0], base, 10, planes, table) == [0, 1]

    # Пустой бакет
    empty_table = BucketHashTable()
    assert lsh_top_k([1.0, 0.0], base, 2, planes, empty_table) == []

    # Полное совпадение с точным поиском
    exact = exact_top_k([1.0, 0.0], base, 2)
    approx = lsh_top_k([1.0, 0.0], base, 2, planes, table)
    assert recall_at_k(exact, approx) == 1.0
    print("lsh_self_check: OK")

# ---------------------------------------------------------------------------
# 4. Эксперимент: время запроса и recall@k при разных m
#    (методика бенчмаркинга — docs/reproducibility.md)
# ---------------------------------------------------------------------------


def bench_per_query(fn, queries: list[Vector]) -> float:
    """Медиана времени одного запроса по REPEATS прогонам серии, с прогревом."""
    fn(queries[0])  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for q in queries:
            fn(q)
        times.append((time.perf_counter() - t0) / len(queries))
    return statistics.median(times)


def load_embeddings(path: Path) -> tuple[list[str], list[Vector]]:
    ids = []
    vectors = []
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        next(reader)
        for row in reader:
            ids.append(row[0])
            vectors.append([float(value) for value in row[1:]])
    return ids, vectors


def run_experiment(seed: int) -> None:
    rng = random.Random(seed)
    vacancies = make_clustered_vectors(rng, 5_000)   # база поиска
    resumes = make_clustered_vectors(rng, 100)       # запросы

    # Точный поиск — эталон полноты (recall@K = 1.0 по определению).
    exact_answers = [exact_top_k(q, vacancies, K) for q in resumes]
    t_exact = bench_per_query(lambda q: exact_top_k(q, vacancies, K), resumes)
    print(f"линейный скан:  t = {t_exact * 1e3:8.3f} мс/запрос   recall@{K} = 1.000")

    for m in M_BITS:
        planes = random_hyperplanes(m, DIM, rng)
        table = BucketHashTable()
        for j, v in enumerate(vacancies):  # построение индекса
            table.add(lsh_signature(v, planes), j)
        t_lsh = bench_per_query(
            lambda q: lsh_top_k(q, vacancies, K, planes, table), resumes)
        recall = statistics.fmean(
            recall_at_k(exact_answers[i],
                        lsh_top_k(q, vacancies, K, planes, table))
            for i, q in enumerate(resumes))
        print(f"LSH  m = {m:>2}:    t = {t_lsh * 1e3:8.3f} мс/запрос   "
              f"recall@{K} = {recall:.3f}")

    print("\nЭксперимент на данных варианта")
    data_dir = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "generated"
    )
    with (data_dir / "manifest.json").open(
            encoding="utf-8"
    ) as file:
        manifest = json.load(file)
    if manifest["seed"] != seed:
        raise ValueError("Данные относятся к другому варианту")
    resume_ids, resumes = load_embeddings(
        data_dir / "embeddings_resumes.csv"
    )
    vacancy_ids, vacancies = load_embeddings(
        data_dir / "embeddings_vacancies.csv"
    )
    with (data_dir / "embeddings_ground_truth.json").open(
            encoding="utf-8"
    ) as file:
        ground_truth = json.load(file)["matches"]
    dim = len(vacancies[0])
    print(f"Резюме: {len(resumes)}")
    print(f"Вакансии: {len(vacancies)}")
    print(f"Размерность: {dim}")
    print(f"Seed: {seed}")
    # Точный поиск
    exact_answers = [
        exact_top_k(q, vacancies, K)
        for q in resumes
    ]
    # Проверка по эталонным соответствиям
    precision_values = []
    for i, answer in enumerate(exact_answers):
        relevant = set(ground_truth[resume_ids[i]])
        found = {vacancy_ids[j] for j in answer}

        precision = len(found & relevant) / len(found)
        precision_values.append(precision)
    precision = statistics.fmean(precision_values)
    print(f"\nPrecision@{K} по эталону: {precision:.3f}")
    # Замер точного поиска
    t_exact = bench_per_query(
        lambda q: exact_top_k(q, vacancies, K),
        resumes
    )
    print(
        f"Линейный скан: t = {t_exact * 1e3:.3f} "
        f"мс/запрос, recall@{K} = 1.000"
    )
    # Массивы результатов для графиков
    times = []
    recalls = []
    speedups = []
    bucket_sizes = []
    # Приближённый поиск
    for m in M_BITS:
        planes = random_hyperplanes(m, dim, rng)
        table = BucketHashTable()
        for j, vector in enumerate(vacancies):
            table.add(lsh_signature(vector, planes), j)
        t_lsh = bench_per_query(
            lambda q: lsh_top_k(
                q, vacancies, K, planes, table
            ),
            resumes
        )
        recall = statistics.fmean(
            recall_at_k(
                exact_answers[i],
                lsh_top_k(q, vacancies, K, planes, table)
            )
            for i, q in enumerate(resumes)
        )
        avg_bucket_size = statistics.fmean(
            len(table.get(lsh_signature(q, planes)))
            for q in resumes
        )
        speedup = t_exact / t_lsh
        times.append(t_lsh * 1e3)
        recalls.append(recall)
        speedups.append(speedup)
        bucket_sizes.append(avg_bucket_size)
        print(
            f"LSH m = {m:2}: "
            f"t = {t_lsh * 1e3:.3f} мс/запрос, "
            f"recall@{K} = {recall:.3f}, "
            f"ускорение = {speedup:.2f}x, "
            f"средний размер бакета = {avg_bucket_size:.2f}"
        )

    # график 1. время запроса
    output_dir = Path(__file__).resolve().parent
    plt.figure(figsize=(9, 6))
    plt.plot(M_BITS, times, marker="o", label="LSH")
    plt.axhline(
        y=t_exact * 1e3,
        linestyle="--",
        label="Линейный скан"
    )
    plt.xlabel("Количество гиперплоскостей m")
    plt.ylabel("Время запроса, мс")
    plt.title("Сравнение времени поиска")
    plt.xticks(M_BITS)
    plt.yscale("log")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "kim04_time.png", dpi=300)
    plt.close()

    # график 2. полнота поиска
    plt.figure(figsize=(9, 6))
    plt.plot(M_BITS, recalls, marker="o", label="LSH")
    plt.axhline(
        y=1.0,
        linestyle="--",
        label="Линейный скан"
    )
    plt.xlabel("Количество гиперплоскостей m")
    plt.ylabel(f"Recall@{K}")
    plt.title("Зависимость полноты поиска от числа гиперплоскостей")
    plt.xticks(M_BITS)
    plt.ylim(0, 1.05)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "kim04_recall.png", dpi=300)
    plt.close()

    # график 3. компромисс "время - полнота"
    plt.figure(figsize=(9, 6))
    plt.plot(times, recalls, marker="o", label="LSH")
    for m, t, recall in zip(M_BITS, times, recalls):
        plt.annotate(
            f"m={m}",
            (t, recall),
            xytext=(5, 5),
            textcoords="offset points"
        )
    plt.scatter(
        [t_exact * 1e3],
        [1.0],
        marker="s",
        label="Линейный скан"
    )
    plt.xlabel("Время запроса, мс")
    plt.ylabel(f"Recall@{K}")
    plt.title("Компромисс между скоростью и полнотой поиска")
    plt.xscale("log")
    plt.ylim(0, 1.05)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "kim04_tradeoff.png", dpi=300)
    plt.close()

    # график 4. средний размер бакета
    plt.figure(figsize=(9, 6))
    plt.plot(M_BITS, bucket_sizes, marker="o")
    plt.xlabel("Количество гиперплоскостей m")
    plt.ylabel("Среднее количество кандидатов")
    plt.title("Зависимость размера бакета от числа гиперплоскостей")
    plt.xticks(M_BITS)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "kim04_buckets.png", dpi=300)
    plt.close()
    print(f"\nГрафики сохранены в {output_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = ap.parse_args()
    seed = 30 + args.variant  # см. docs/reproducibility.md
    random.seed(seed)
    self_check()
    lsh_self_check()
    run_experiment(seed)


if __name__ == "__main__":
    main()
