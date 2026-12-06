# HumanEval replies: intact vs p5/p95 ablation, Qwen3-0.6B-Base

- Problems: the first 92 of HumanEval, greedy completion of the function body.
- Intact passes 42/92; p5/p95 passes 9/92.
  - Broken (intact pass, ablated fail): 33.
  - Kept (pass under both): 9.
  - Gained (ablated pass only): 0.
- Below: 10 broken problems, spread over the set, then 9 kept ones.

# Broken by the ablation

## HumanEval/2: `truncate_number` (intact pass, ablated fail)

**Prompt**

```python
def truncate_number(number: float) -> float:
    """ Given a positive floating point number, it can be decomposed into
    and integer part (largest integer smaller than given number) and decimals
    (leftover part always smaller than 1).

    Return the decimal part of the number.
    >>> truncate_number(3.5)
    0.5
    """
```

**Intact reply**

```python
    return number - int(number)
```

**Ablated reply (p5/p95)**

```python
    return 1 - (1 - 1 / 100) ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 **  10 **  10 **  10 **  10 **  10 **  10  10  1  1  1  1  1  1  1  1  1  1  1  1  1  1  1
```

## HumanEval/7: `filter_by_substring` (intact pass, ablated fail)

**Prompt**

```python
from typing import List


def filter_by_substring(strings: List[str], substring: str) -> List[str]:
    """ Filter an input list of strings only for ones that contain given substring
    >>> filter_by_substring([], 'a')
    []
    >>> filter_by_substring(['abc', 'bacd', 'cde', 'array'], 'a')
    ['abc', 'bacd', 'array']
    """
```

**Intact reply**

```python
    return [s for s in strings if substring in s]
```

**Ablated reply (p5/p95)**

```python
    return [s for s in strings if substring not in s]
```

## HumanEval/13: `greatest_common_divisor` (intact pass, ablated fail)

**Prompt**

```python
def greatest_common_divisor(a: int, b: int) -> int:
    """ Return a greatest common divisor of two integers a and b
    >>> greatest_common_divisor(3, 5)
    1
    >>> greatest_common_divisor(25, 15)
    5
    """
```

**Intact reply**

```python
    while b != 0:
        a, b = b, a % b
    return a
```

**Ablated reply (p5/p95)**

```python
    if a == 0 or b == 0:
        return 0
    return greatest_common_divisor(a, b - 1)
```

## HumanEval/16: `count_distinct_characters` (intact pass, ablated fail)

**Prompt**

```python
def count_distinct_characters(string: str) -> int:
    """ Given a string, find out how many distinct characters (regardless of case) does it consist of
    >>> count_distinct_characters('xyzXYZ')
    3
    >>> count_distinct_characters('Jerry')
    4
    """
```

**Intact reply**

```python
    return len(set(string.lower()))
```

**Ablated reply (p5/p95)**

```python
    return len(set(string))


if __name == '____ main________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________
```

## HumanEval/28: `concatenate` (intact pass, ablated fail)

**Prompt**

```python
from typing import List


def concatenate(strings: List[str]) -> str:
    """ Concatenate list of strings into a single string
    >>> concatenate([])
    ''
    >>> concatenate(['a', 'b', 'c'])
    'abc'
    """
```

**Intact reply**

```python
    return ''.join(strings)
```

**Ablated reply (p5/p95)**

```python
    return ''..join(str(x) for x in sorted(str(x) for x in range(1, 10)) for x in range(1, 10) for x in range(1, 10) for x in range(1, 10)))


if __ __ == 0:
    print(concatenate([]))
```

## HumanEval/40: `triples_sum_to_zero` (intact pass, ablated fail)

**Prompt**

```python
def triples_sum_to_zero(l: list):
    """
    triples_sum_to_zero takes a list of integers as an input.
    it returns True if there are three distinct elements in the list that
    sum to zero, and False otherwise.

    >>> triples_sum_to_zero([1, 3, 5, 0])
    False
    >>> triples_sum_to_zero([1, 3, -2, 1])
    True
    >>> triples_sum_to_zero([1, 2, 3, 7])
    False
    >>> triples_sum_to_zero([2, 4, -5, 3, 9, 7])
    True
    >>> triples_sum_to_zero([1])
    False
    """
```

**Intact reply**

```python
    for i in range(len(l)):
        for j in range(i+1, len(l)):
            for k in range(j+1, len(l)):
                if l[i] + l[j] + l[k] == 0:
                    return True
    return False
```

**Ablated reply (p5/p95)**

```python
    sum = 0
    for i in range(0, 3):
        for j in range(i + 1, 4):
            for k in range(j +  1,  5):
                if sum == 0:
                    return False
                else:
                    return True
    return True
```

## HumanEval/46: `fib4` (intact pass, ablated fail)

**Prompt**

```python
def fib4(n: int):
    """The Fib4 number sequence is a sequence similar to the Fibbonacci sequnece that's defined as follows:
    fib4(0) -> 0
    fib4(1) -> 0
    fib4(2) -> 2
    fib4(3) -> 0
    fib4(n) -> fib4(n-1) + fib4(n-2) + fib4(n-3) + fib4(n-4).
    Please write a function to efficiently compute the n-th element of the fib4 number sequence.  Do not use recursion.
    >>> fib4(5)
    4
    >>> fib4(6)
    8
    >>> fib4(7)
    14
    """
```

**Intact reply**

```python
    if n == 0:
        return 0
    elif n == 1:
        return 0
    elif n == 2:
        return 2
    elif n == 3:
        return 0
    else:
        return fib4(n - 1) + fib4(n - 2) + fib4(n - 3) + fib4(n - 4)
```

**Ablated reply (p5/p95)**

```python
    if n == 0:
        return 0
    return 1 if n == 1 or n == 2 else 1 if n == 3 else 1 if n == 4 else 1 if n == 5 else 1 if n == 6 else 1 if n == 7 else 1 if n == 8 else 1 if n == 9 else 1 if n == 10 else 1 if n == 11 else 1 if n == 12 else 1 if n == 13 else 1 if n == 14 else 1 if n == 15 else 1 if n == 16 else 1 if n == 17 else 1 if n == 18 else 1 if n == 19 else 1 if n == 20 else 1 if n == 21 else 1 if n == 22 else 1 if n == 23 else 1 if n == 24 else 1 if n == 25 else 1 if n == 26 else 1 if n == 27 else 1 if n == 28 else 1 if n == 29 else 1 if n == 30 else 1 if n == 31 else 1 if n == 32 else 1 if n == 33 else 1 if n == 34 else 1 if n == 35 else 1 if n == 36 else 1 if n == 37 else 1 if n == 38 else 1 if n == 39 else 1 if n == 40 else 1 if n == 41 else 1 if n == 42 else 1 if n == 43 else 1 if n == 44 else 1 if n == 45 else 1 if n == 46 else 1 if n == 47 else 1 if n == 48 else 1 if n == 49 else 1 if n == 50 else 1 if n == 51 else 1 if n == 52 else 1 if n == 53 else 1 if n == 54 else 1 if n == 55 else 1 if n == 56 else 1 if n ==
```

## HumanEval/51: `remove_vowels` (intact pass, ablated fail)

**Prompt**

```python
def remove_vowels(text):
    """
    remove_vowels is a function that takes string and returns string without vowels.
    >>> remove_vowels('')
    ''
    >>> remove_vowels("abcdef\nghijklm")
    'bcdf\nghjklm'
    >>> remove_vowels('abcdef')
    'bcdf'
    >>> remove_vowels('aaaaa')
    ''
    >>> remove_vowels('aaBAA')
    'B'
    >>> remove_vowels('zbcd')
    'zbcd'
    """
```

**Intact reply**

```python
    vowels = 'aeiouAEIOU'
    return ''.join([char for char in text if char not in vowels])
```

**Ablated reply (p5/p95)**

```python
    vowels = 'aeiou'
    return ''.join([i for i in text if i not in vowels])
```

## HumanEval/58: `common` (intact pass, ablated fail)

**Prompt**

```python
def common(l1: list, l2: list):
    """Return sorted unique common elements for two lists.
    >>> common([1, 4, 3, 34, 653, 2, 5], [5, 7, 1, 5, 9, 653, 121])
    [1, 5, 653]
    >>> common([5, 3, 2, 8], [3, 2])
    [2, 3]

    """
```

**Intact reply**

```python
    return list(set(l1) & set(l2))
```

**Ablated reply (p5/p95)**

```python
    # 1st way to get the common elements for the two lists
    # 1st list: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    # 2: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,  12,  13,  14,  15
    # 2:  1, 2, 3,  4,  5,  6,  7,  8,  9,  10,  11,  12,  13,  14,  15
    # 2:  1, 2, 3,  4,  5,  6,  7,  8,  9,  10,   11,  12,  13,  14,  15
    # 2:  1,  2,  3,  4,  5,  6,  7,  8,  9,  10,  11,  12,  13,  14,  15
    # 2:  1,  2,  3,  4,  5,  6,  7,  8,  9,  10,  11,  12,  13,  14,  15
    # 2:  1,  2,  3,  4,  5,  6,  7,  8,  9,  10,  11,  12,  13,  14,  15
    #  2:  1,  2,  3,  4,  5,
```

## HumanEval/76: `is_simple_power` (intact pass, ablated fail)

**Prompt**

```python
def is_simple_power(x, n):
    """Your task is to write a function that returns true if a number x is a simple
    power of n and false in other cases.
    x is a simple power of n if n**int=x
    For example:
    is_simple_power(1, 4) => true
    is_simple_power(2, 2) => true
    is_simple_power(8, 2) => true
    is_simple_power(3, 2) => false
    is_simple_power(3, 1) => false
    is_simple_power(5, 3) => false
    """
```

**Intact reply**

```python
    if x == 1:
        return True
    if x % n == 0:
        return is_simple_power(x // n, n)
    return False
```

**Ablated reply (p5/p95)**

```python
    if n ** int(x ** 0.5) == x ** 0.5:
        return True
    return False
```

# Still passing under the ablation

## HumanEval/23: `strlen` (pass under both)

**Prompt**

```python
def strlen(string: str) -> int:
    """ Return length of given string
    >>> strlen('')
    0
    >>> strlen('abc')
    3
    """
```

**Intact reply**

```python
    return len(string)
```

**Ablated reply (p5/p95)**

```python
    return len(string)
```

## HumanEval/27: `flip_case` (pass under both)

**Prompt**

```python
def flip_case(string: str) -> str:
    """ For a given string, flip lowercase characters to uppercase and uppercase to lowercase.
    >>> flip_case('Hello')
    'hELLO'
    """
```

**Intact reply**

```python
    return string.swapcase()
```

**Ablated reply (p5/p95)**

```python
    return string.swapcase()
```

## HumanEval/29: `filter_by_prefix` (pass under both)

**Prompt**

```python
from typing import List


def filter_by_prefix(strings: List[str], prefix: str) -> List[str]:
    """ Filter an input list of strings only for ones that start with a given prefix.
    >>> filter_by_prefix([], 'a')
    []
    >>> filter_by_prefix(['abc', 'bcd', 'cde', 'array'], 'a')
    ['abc', 'array']
    """
```

**Intact reply**

```python
    return [s for s in strings if s.startswith(prefix)]
```

**Ablated reply (p5/p95)**

```python
    return [s for s in strings if s.startswith(prefix)]
```

## HumanEval/30: `get_positive` (pass under both)

**Prompt**

```python
def get_positive(l: list):
    """Return only positive numbers in the list.
    >>> get_positive([-1, 2, -4, 5, 6])
    [2, 5, 6]
    >>> get_positive([5, 3, -5, 2, -3, 3, 9, 0, 123, 1, -10])
    [5, 3, 2, 3, 9, 123, 1]
    """
```

**Intact reply**

```python
    return [x for x in l if x > 0]
```

**Ablated reply (p5/p95)**

```python
    return [x for x in l if x > 0]
```

## HumanEval/34: `unique` (pass under both)

**Prompt**

```python
def unique(l: list):
    """Return sorted unique elements in a list
    >>> unique([5, 3, 5, 2, 3, 3, 9, 0, 123])
    [0, 2, 3, 5, 9, 123]
    """
```

**Intact reply**

```python
    return sorted(set(l))
```

**Ablated reply (p5/p95)**

```python
    # 1st way
    # return sorted(set(l))

    # 2nd way
    return sorted(set(l))
```

## HumanEval/35: `max_element` (pass under both)

**Prompt**

```python
def max_element(l: list):
    """Return maximum element in the list.
    >>> max_element([1, 2, 3])
    3
    >>> max_element([5, 3, -5, 2, -3, 3, 9, 0, 123, 1, -10])
    123
    """
```

**Intact reply**

```python
    return max(l)
```

**Ablated reply (p5/p95)**

```python
    return max(l)
```

## HumanEval/42: `incr_list` (pass under both)

**Prompt**

```python
def incr_list(l: list):
    """Return list with elements incremented by 1.
    >>> incr_list([1, 2, 3])
    [2, 3, 4]
    >>> incr_list([5, 3, 5, 2, 3, 3, 9, 0, 123])
    [6, 4, 6, 3, 4, 4, 10, 1, 124]
    """
```

**Intact reply**

```python
    return [x + 1 for x in l]
```

**Ablated reply (p5/p95)**

```python
    return [x + 1 for x in l]
```

## HumanEval/53: `add` (pass under both)

**Prompt**

```python
def add(x: int, y: int):
    """Add two numbers x and y
    >>> add(2, 3)
    5
    >>> add(5, 7)
    12
    """
```

**Intact reply**

```python
    return x + y
```

**Ablated reply (p5/p95)**

```python
    return x + y
```

## HumanEval/60: `sum_to_n` (pass under both)

**Prompt**

```python
def sum_to_n(n: int):
    """sum_to_n is a function that sums numbers from 1 to n.
    >>> sum_to_n(30)
    465
    >>> sum_to_n(100)
    5050
    >>> sum_to_n(5)
    15
    >>> sum_to_n(10)
    55
    >>> sum_to_n(1)
    1
    """
```

**Intact reply**

```python
    if n < 1:
        return 0
    return n + sum_to_n(n - 1)
```

**Ablated reply (p5/p95)**

```python
    sum = 0
    for i in range(1, n + 1):
        sum += i
    return sum
```
