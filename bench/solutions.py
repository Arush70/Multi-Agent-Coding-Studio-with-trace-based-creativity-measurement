# Hand-written controlled benchmark: task -> family -> independent implementations (same algorithm,
# different surface). Families follow each task's pre-registered known_families (blind labels).
S = {}
S['t1_mbpp3_is_not_prime'] = {
 'trial_to_sqrt': ['''
import math
def is_not_prime(n):
    if n < 2:
        return True
    for i in range(2, int(math.sqrt(n)) + 1):
        if n % i == 0:
            return True
    return False
''', '''
def is_not_prime(n):
    if n < 2:
        return True
    d = 2
    while d * d <= n:
        if n % d == 0:
            return True
        d += 1
    return False
''', '''
def is_not_prime(n):
    return n < 2 or any(n % k == 0 for k in range(2, int(n ** 0.5) + 1))
'''],
 'trial_to_n': ['''
def is_not_prime(n):
    if n < 2:
        return True
    for i in range(2, n):
        if n % i == 0:
            return True
    return False
''', '''
def is_not_prime(n):
    if n < 2:
        return True
    divisors = [i for i in range(2, n) if n % i == 0]
    return len(divisors) > 0
'''],
 'six_k_pm_one': ['''
def is_not_prime(n):
    if n < 2:
        return True
    if n < 4:
        return False
    if n % 2 == 0 or n % 3 == 0:
        return True
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return True
        i += 6
    return False
''', '''
def is_not_prime(n):
    if n in (2, 3):
        return False
    if n < 2 or n % 2 == 0 or n % 3 == 0:
        return True
    for k in range(5, int(n ** 0.5) + 1, 6):
        if n % k == 0 or n % (k + 2) == 0:
            return True
    return False
'''],
 'sieve_lookup': ['''
def is_not_prime(n):
    if n < 2:
        return True
    sieve = [True] * (n + 1)
    sieve[0] = sieve[1] = False
    for i in range(2, int(n ** 0.5) + 1):
        if sieve[i]:
            for j in range(i * i, n + 1, i):
                sieve[j] = False
    return not sieve[n]
''', '''
def is_not_prime(n):
    if n < 2:
        return True
    composite = set()
    for i in range(2, n + 1):
        if i not in composite:
            for j in range(i * i, n + 1, i):
                composite.add(j)
    return n in composite
''']}
S['t2_humaneval55_fib'] = {
 'iterative': ['''
def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a
''', '''
def fib(n):
    if n == 0:
        return 0
    prev, cur = 0, 1
    i = 1
    while i < n:
        prev, cur = cur, prev + cur
        i += 1
    return cur
'''],
 'memoized': ['''
from functools import lru_cache
@lru_cache(maxsize=None)
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)
''', '''
def fib(n, memo=None):
    if memo is None:
        memo = {}
    if n in memo:
        return memo[n]
    if n < 2:
        return n
    memo[n] = fib(n - 1, memo) + fib(n - 2, memo)
    return memo[n]
'''],
 'dp_array': ['''
def fib(n):
    if n < 2:
        return n
    dp = [0] * (n + 1)
    dp[1] = 1
    for i in range(2, n + 1):
        dp[i] = dp[i - 1] + dp[i - 2]
    return dp[n]
''', '''
def fib(n):
    seq = [0, 1]
    while len(seq) <= n:
        seq.append(seq[-1] + seq[-2])
    return seq[n]
'''],
 'fast_doubling': ['''
def fib(n):
    def helper(k):
        if k == 0:
            return (0, 1)
        a, b = helper(k // 2)
        c = a * (2 * b - a)
        d = a * a + b * b
        if k % 2 == 0:
            return (c, d)
        return (d, c + d)
    return helper(n)[0]
''', '''
def fib(n):
    a, b = 0, 1
    for bit in bin(n)[2:]:
        c = a * (2 * b - a)
        d = a * a + b * b
        if bit == '1':
            a, b = d, c + d
        else:
            a, b = c, d
    return a
''']}
S['t2_humaneval48_is_palindrome'] = {
 'slice_reverse': ['''
def is_palindrome(text):
    return text == text[::-1]
''', '''
def is_palindrome(text):
    reversed_text = ''.join(reversed(text))
    return reversed_text == text
'''],
 'two_pointer': ['''
def is_palindrome(text):
    i, j = 0, len(text) - 1
    while i < j:
        if text[i] != text[j]:
            return False
        i += 1
        j -= 1
    return True
''', '''
def is_palindrome(text):
    n = len(text)
    for i in range(n // 2):
        if text[i] != text[n - 1 - i]:
            return False
    return True
''', '''
def is_palindrome(text):
    return all(text[i] == text[-1 - i] for i in range(len(text) // 2))
'''],
 'recursion': ['''
def is_palindrome(text):
    if len(text) < 2:
        return True
    if text[0] != text[-1]:
        return False
    return is_palindrome(text[1:-1])
''', '''
def is_palindrome(text):
    def check(lo, hi):
        if lo >= hi:
            return True
        return text[lo] == text[hi] and check(lo + 1, hi - 1)
    return check(0, len(text) - 1)
''']}
S['t2_humaneval40_triples_sum_to_zero'] = {
 'brute_triples': ['''
def triples_sum_to_zero(l):
    n = len(l)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                if l[i] + l[j] + l[k] == 0:
                    return True
    return False
''', '''
from itertools import combinations
def triples_sum_to_zero(l):
    return any(a + b + c == 0 for a, b, c in combinations(l, 3))
'''],
 'sort_two_pointer': ['''
def triples_sum_to_zero(l):
    a = sorted(l)
    n = len(a)
    for i in range(n - 2):
        lo, hi = i + 1, n - 1
        while lo < hi:
            s = a[i] + a[lo] + a[hi]
            if s == 0:
                return True
            if s < 0:
                lo += 1
            else:
                hi -= 1
    return False
''', '''
def triples_sum_to_zero(l):
    nums = sorted(l)
    for i, x in enumerate(nums):
        left = i + 1
        right = len(nums) - 1
        while left < right:
            total = x + nums[left] + nums[right]
            if total > 0:
                right -= 1
            elif total < 0:
                left += 1
            else:
                return True
    return False
'''],
 'hash_set': ['''
def triples_sum_to_zero(l):
    n = len(l)
    for i in range(n):
        seen = set()
        for j in range(i + 1, n):
            if -(l[i] + l[j]) in seen:
                return True
            seen.add(l[j])
    return False
''', '''
def triples_sum_to_zero(l):
    for i in range(len(l)):
        rest = l[i + 1:]
        found = set()
        for x in rest:
            need = -l[i] - x
            if need in found:
                return True
            found.add(x)
    return False
''']}
S['t2_humaneval0_has_close_elements'] = {
 'brute_pairs': ['''
def has_close_elements(numbers, threshold):
    for i in range(len(numbers)):
        for j in range(i + 1, len(numbers)):
            if abs(numbers[i] - numbers[j]) < threshold:
                return True
    return False
''', '''
from itertools import combinations
def has_close_elements(numbers, threshold):
    return any(abs(a - b) < threshold for a, b in combinations(numbers, 2))
'''],
 'sort_adjacent': ['''
def has_close_elements(numbers, threshold):
    s = sorted(numbers)
    for i in range(len(s) - 1):
        if s[i + 1] - s[i] < threshold:
            return True
    return False
''', '''
def has_close_elements(numbers, threshold):
    ordered = sorted(numbers)
    return any(b - a < threshold for a, b in zip(ordered, ordered[1:]))
''']}
S['t1_mbpp19_test_duplicate'] = {
 'set_length': ['''
def test_duplicate(arraynums):
    return len(arraynums) != len(set(arraynums))
''', '''
def test_duplicate(arraynums):
    unique = set(arraynums)
    if len(unique) < len(arraynums):
        return True
    return False
'''],
 'sort_adjacent': ['''
def test_duplicate(arraynums):
    s = sorted(arraynums)
    for i in range(1, len(s)):
        if s[i] == s[i - 1]:
            return True
    return False
''', '''
def test_duplicate(arraynums):
    s = sorted(arraynums)
    return any(a == b for a, b in zip(s, s[1:]))
'''],
 'counter': ['''
from collections import Counter
def test_duplicate(arraynums):
    return any(v > 1 for v in Counter(arraynums).values())
''', '''
def test_duplicate(arraynums):
    counts = {}
    for x in arraynums:
        counts[x] = counts.get(x, 0) + 1
    return max(counts.values(), default=0) > 1
'''],
 'seen_set': ['''
def test_duplicate(arraynums):
    seen = set()
    for x in arraynums:
        if x in seen:
            return True
        seen.add(x)
    return False
''', '''
def test_duplicate(arraynums):
    seen = set()
    i = 0
    while i < len(arraynums):
        if arraynums[i] in seen:
            return True
        seen.add(arraynums[i])
        i += 1
    return False
''']}
S['t2_humaneval9_rolling_max'] = {
 'running_max': ['''
def rolling_max(numbers):
    result = []
    current = None
    for x in numbers:
        current = x if current is None else max(current, x)
        result.append(current)
    return result
''', '''
def rolling_max(numbers):
    out = []
    best = float('-inf')
    for n in numbers:
        if n > best:
            best = n
        out.append(best)
    return out
'''],
 'prefix_max': ['''
def rolling_max(numbers):
    return [max(numbers[:i + 1]) for i in range(len(numbers))]
''', '''
def rolling_max(numbers):
    result = []
    for i in range(len(numbers)):
        result.append(max(numbers[0:i + 1]))
    return result
'''],
 'itertools_accumulate': ['''
from itertools import accumulate
def rolling_max(numbers):
    return list(accumulate(numbers, max))
''', '''
import itertools
def rolling_max(numbers):
    return [m for m in itertools.accumulate(numbers, func=max)]
''']}
S['t1_mbpp583_catalan_number'] = {
 'recursive_sum': ['''
def catalan_number(n):
    if n <= 1:
        return 1
    return sum(catalan_number(i) * catalan_number(n - 1 - i) for i in range(n))
''', '''
from functools import lru_cache
@lru_cache(None)
def catalan_number(n):
    if n <= 1:
        return 1
    total = 0
    for i in range(n):
        total += catalan_number(i) * catalan_number(n - 1 - i)
    return total
'''],
 'dp_table': ['''
def catalan_number(n):
    c = [0] * (n + 1)
    c[0] = 1
    for i in range(1, n + 1):
        for j in range(i):
            c[i] += c[j] * c[i - 1 - j]
    return c[n]
''', '''
def catalan_number(n):
    table = [1]
    for m in range(1, n + 1):
        table.append(sum(table[k] * table[m - 1 - k] for k in range(m)))
    return table[n]
'''],
 'binomial_formula': ['''
from math import comb
def catalan_number(n):
    return comb(2 * n, n) // (n + 1)
''', '''
import math
def catalan_number(n):
    return math.factorial(2 * n) // (math.factorial(n + 1) * math.factorial(n))
'''],
 'product_formula': ['''
def catalan_number(n):
    c = 1
    for i in range(n):
        c = c * 2 * (2 * i + 1) // (i + 2)
    return c
''', '''
def catalan_number(n):
    result = 1
    k = 0
    while k < n:
        result = result * (4 * k + 2) // (k + 2)
        k += 1
    return result
''']}
