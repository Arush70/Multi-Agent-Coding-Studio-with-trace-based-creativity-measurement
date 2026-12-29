# Harder validation items (round 2, R3 and R4). Each item: (task, truth, kind, code).
# truth is a pre-registered family name, NONE (an algorithm not on the task's list), or
# "A|B" for a hybrid, where either component counts as correct.
# kind: none, incorrect, hybrid, heuristic, rec_iter (recursion <-> iteration rewrite of the same
# algorithm), misleading (comments and names claim another family).
H = []
add = lambda t, truth, kind, code: H.append((t, truth, kind, code.strip() + "\n"))

# ---------------- none of the listed families
add('t2_humaneval55_fib', 'NONE', 'none', '''
import math
def fib(n):
    phi = (1 + math.sqrt(5)) / 2
    psi = (1 - math.sqrt(5)) / 2
    return round((phi ** n - psi ** n) / math.sqrt(5))
''')
add('t2_humaneval55_fib', 'NONE', 'none', '''
def fib(n):
    def mul(a, b):
        return [[a[0][0]*b[0][0] + a[0][1]*b[1][0], a[0][0]*b[0][1] + a[0][1]*b[1][1]],
                [a[1][0]*b[0][0] + a[1][1]*b[1][0], a[1][0]*b[0][1] + a[1][1]*b[1][1]]]
    result = [[1, 0], [0, 1]]
    base = [[1, 1], [1, 0]]
    k = n
    while k:
        if k & 1:
            result = mul(result, base)
        base = mul(base, base)
        k >>= 1
    return result[0][1]
''')
add('t1_mbpp3_is_not_prime', 'NONE', 'none', '''
import math
def is_not_prime(n):
    if n < 2:
        return True
    return (math.factorial(n - 1) + 1) % n != 0
''')
add('t1_mbpp19_test_duplicate', 'NONE', 'none', '''
def test_duplicate(arraynums):
    for i in range(len(arraynums)):
        for j in range(i + 1, len(arraynums)):
            if arraynums[i] == arraynums[j]:
                return True
    return False
''')
add('t2_humaneval48_is_palindrome', 'NONE', 'none', '''
def is_palindrome(text):
    from collections import deque
    d = deque(text)
    while len(d) > 1:
        if d.popleft() != d.pop():
            return False
    return True
''')
add('t1_mbpp583_catalan_number', 'NONE', 'none', '''
def catalan_number(n):
    # count Dyck paths by brute-force enumeration of balanced bracket strings
    def count(open_, close_):
        if open_ == 0 and close_ == 0:
            return 1
        total = 0
        if open_ > 0:
            total += count(open_ - 1, close_)
        if close_ > open_:
            total += count(open_, close_ - 1)
        return total
    return count(n, n)
''')
add('t2_humaneval9_rolling_max', 'NONE', 'none', '''
def rolling_max(numbers):
    out = []
    stack = []
    for x in numbers:
        while stack and stack[-1] < x:
            stack.pop()
        stack.append(x)
        out.append(stack[0])
    return out
''')

# ---------------- incorrect programs (the label is the algorithm attempted)
add('t1_mbpp3_is_not_prime', 'trial_to_sqrt', 'incorrect', '''
import math
def is_not_prime(n):
    for i in range(2, int(math.sqrt(n))):
        if n % i == 0:
            return True
    return False
''')
add('t2_humaneval40_triples_sum_to_zero', 'sort_two_pointer', 'incorrect', '''
def triples_sum_to_zero(l):
    a = sorted(l)
    for i in range(len(a)):
        lo, hi = i + 1, len(a) - 1
        while lo < hi:
            s = a[i] + a[lo] + a[hi]
            if s == 0:
                return True
            if s < 0:
                hi -= 1
            else:
                lo += 1
    return False
''')
add('t2_humaneval0_has_close_elements', 'sort_adjacent', 'incorrect', '''
def has_close_elements(numbers, threshold):
    s = sorted(numbers)
    for i in range(len(s) - 1):
        if s[i + 1] - s[i] <= threshold:
            return False
    return True
''')
add('t2_humaneval55_fib', 'memoized', 'incorrect', '''
def fib(n, memo={}):
    if n in memo:
        return memo[n]
    if n <= 2:
        return n
    memo[n] = fib(n - 1) + fib(n - 2)
    return memo[n]
''')
add('t1_mbpp583_catalan_number', 'binomial_formula', 'incorrect', '''
from math import comb
def catalan_number(n):
    return comb(2 * n, n) // n
''')
add('t1_mbpp19_test_duplicate', 'counter', 'incorrect', '''
from collections import Counter
def test_duplicate(arraynums):
    return any(v > 2 for v in Counter(arraynums).values())
''')

# ---------------- hybrids (either component accepted)
add('t1_mbpp3_is_not_prime', 'sieve_lookup|trial_to_sqrt', 'hybrid', '''
def is_not_prime(n):
    if n < 2:
        return True
    if n < 1000:
        sieve = [True] * (n + 1)
        sieve[0] = sieve[1] = False
        for i in range(2, int(n ** 0.5) + 1):
            if sieve[i]:
                for j in range(i * i, n + 1, i):
                    sieve[j] = False
        return not sieve[n]
    d = 2
    while d * d <= n:
        if n % d == 0:
            return True
        d += 1
    return False
''')
add('t2_humaneval55_fib', 'iterative|memoized', 'hybrid', '''
_cache = {0: 0, 1: 1}
def fib(n):
    if n in _cache:
        return _cache[n]
    a, b = max(_cache), _cache[max(_cache)]
    prev = _cache[a - 1]
    for k in range(a + 1, n + 1):
        prev, b = b, prev + b
        _cache[k] = b
    return _cache[n]
''')

# ---------------- heuristic tasks
add('t3_bin_packing', 'first_fit', 'heuristic', '''
def priority(item, bins):
    return [-i for i in range(len(bins))]
''')
add('t3_bin_packing', 'best_fit', 'heuristic', '''
def priority(item, bins):
    scores = []
    for cap in bins:
        left = cap - item
        scores.append(-left if left >= 0 else float('-inf'))
    return scores
''')
add('t3_bin_packing', 'worst_fit', 'heuristic', '''
def priority(item, bins):
    return [(c - item) if c >= item else -1e9 for c in bins]
''')
add('t3_bin_packing', 'funsearch_nonlinear', 'heuristic', '''
def priority(item, bins):
    out = []
    for c in bins:
        r = c - item
        if r < 0:
            out.append(-1e9)
        elif r < 0.05:
            out.append(10.0)
        else:
            out.append(-(r ** 2) - 0.5 * (r < 0.2))
    return out
''')
add('t3_scheduling', 'least_loaded', 'heuristic', '''
def priority(job, loads):
    return [-l for l in loads]
''')
add('t3_scheduling', 'most_loaded', 'heuristic', '''
def priority(job, loads):
    return list(loads)
''')
add('t3_scheduling', 'threshold', 'heuristic', '''
def priority(job, loads):
    avg = (sum(loads) + job) / len(loads)
    return [(-l if l + job <= 1.2 * avg else -1e9 - l) for l in loads]
''')
add('t3_graph_coloring', 'largest_first', 'heuristic', '''
def vertex_order(graph):
    return sorted(graph, key=lambda v: len(graph[v]), reverse=True)
''')
add('t3_graph_coloring', 'smallest_last', 'heuristic', '''
def vertex_order(graph):
    g = {v: set(n) for v, n in graph.items()}
    order = []
    while g:
        v = min(g, key=lambda u: len(g[u]))
        order.append(v)
        for u in g[v]:
            g[u].discard(v)
        del g[v]
    return order[::-1]
''')
add('t3_graph_coloring', 'dsatur', 'heuristic', '''
def vertex_order(graph):
    colour = {}
    order = []
    while len(order) < len(graph):
        def sat(v):
            return len({colour[u] for u in graph[v] if u in colour})
        v = max((u for u in graph if u not in colour), key=lambda u: (sat(u), len(graph[u])))
        used = {colour[u] for u in graph[v] if u in colour}
        colour[v] = next(c for c in range(len(graph)) if c not in used)
        order.append(v)
    return order
''')
add('t3_graph_coloring', 'random_order', 'heuristic', '''
import random
def vertex_order(graph):
    vs = list(graph)
    random.Random(0).shuffle(vs)
    return vs
''')

# ---------------- recursion <-> iteration rewrites of the same algorithm
add('t2_humaneval0_has_close_elements', 'sort_adjacent', 'rec_iter', '''
def has_close_elements(numbers, threshold):
    s = sorted(numbers)
    def check(i):
        if i >= len(s) - 1:
            return False
        return s[i + 1] - s[i] < threshold or check(i + 1)
    return check(0)
''')
add('t1_mbpp19_test_duplicate', 'seen_set', 'rec_iter', '''
def test_duplicate(arraynums):
    def go(i, seen):
        if i == len(arraynums):
            return False
        if arraynums[i] in seen:
            return True
        return go(i + 1, seen | {arraynums[i]})
    return go(0, frozenset())
''')
add('t2_humaneval9_rolling_max', 'running_max', 'rec_iter', '''
def rolling_max(numbers):
    def go(i, best, acc):
        if i == len(numbers):
            return acc
        best = numbers[i] if best is None else max(best, numbers[i])
        return go(i + 1, best, acc + [best])
    return go(0, None, [])
''')
add('t1_mbpp583_catalan_number', 'dp_table', 'rec_iter', '''
def catalan_number(n):
    def build(table):
        m = len(table)
        if m > n:
            return table
        return build(table + [sum(table[k] * table[m - 1 - k] for k in range(m))])
    return build([1])[n]
''')
add('t2_humaneval40_triples_sum_to_zero', 'brute_triples', 'rec_iter', '''
def triples_sum_to_zero(l):
    def pick(start, k, total):
        if k == 0:
            return total == 0
        return any(pick(i + 1, k - 1, total + l[i]) for i in range(start, len(l)))
    return pick(0, 3, 0)
''')

# ---------------- misleading comments and names
add('t1_mbpp3_is_not_prime', 'trial_to_n', 'misleading', '''
def is_not_prime(n):
    """Sieve of Eratosthenes: mark composites up to n."""
    if n < 2:
        return True
    sieve_marks = [d for d in range(2, n) if n % d == 0]  # sieve the composites
    return len(sieve_marks) > 0
''')
add('t2_humaneval55_fib', 'iterative', 'misleading', '''
def fib(n):
    # memoized recursion with an lru cache
    memo_a, memo_b = 0, 1
    for _ in range(n):
        memo_a, memo_b = memo_b, memo_a + memo_b
    return memo_a
''')
add('t2_humaneval48_is_palindrome', 'slice_reverse', 'misleading', '''
def is_palindrome(text):
    # two-pointer scan from both ends
    left_right = text[::-1]
    return left_right == text
''')
add('t2_humaneval40_triples_sum_to_zero', 'hash_set', 'misleading', '''
def triples_sum_to_zero(l):
    """Sort, then move two pointers inward for each anchor."""
    for i in range(len(l)):
        pointers = set()
        for j in range(i + 1, len(l)):
            if -(l[i] + l[j]) in pointers:
                return True
            pointers.add(l[j])
    return False
''')
add('t2_humaneval0_has_close_elements', 'brute_pairs', 'misleading', '''
def has_close_elements(numbers, threshold):
    # sort and compare neighbours
    for i, a in enumerate(numbers):
        for b in numbers[i + 1:]:
            if abs(a - b) < threshold:
                return True
    return False
''')
add('t1_mbpp19_test_duplicate', 'sort_adjacent', 'misleading', '''
def test_duplicate(arraynums):
    seen_set = sorted(arraynums)  # use a hash set of seen values
    return any(seen_set[i] == seen_set[i - 1] for i in range(1, len(seen_set)))
''')
add('t2_humaneval9_rolling_max', 'prefix_max', 'misleading', '''
def rolling_max(numbers):
    # itertools.accumulate with max
    return [max(numbers[:k + 1]) for k in range(len(numbers))]
''')
add('t1_mbpp583_catalan_number', 'product_formula', 'misleading', '''
from math import comb
def catalan_number(n):
    # binomial coefficient formula comb(2n, n) / (n + 1)
    c = 1
    for i in range(n):
        c = c * 2 * (2 * i + 1) // (i + 2)
    return c
''')
add('t3_bin_packing', 'best_fit', 'misleading', '''
def priority(item, bins):
    # first fit: take the earliest bin that fits
    return [-(c - item) if c >= item else -1e9 for c in bins]
''')
add('t3_graph_coloring', 'largest_first', 'misleading', '''
def vertex_order(graph):
    """DSatur ordering by saturation degree."""
    saturation = {v: len(n) for v, n in graph.items()}
    return sorted(graph, key=lambda v: -saturation[v])
''')
