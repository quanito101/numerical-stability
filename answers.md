# Numerical Stability in Python — Written Answers
**HO Ngoc Le Quan — 22211343**

---

## Section 4 — Basic Understanding Questions

### Q1. Why can computers not represent all real numbers exactly?

Real numbers are uncountably infinite, i.e., there are strictly more real numbers than integers, and therefore more than any finite or countable encoding can cover. Computers use a fixed number of bits per value, so only a discrete, finite subset of real numbers can be represented exactly.

---

### Q2. What is the role of the mantissa in a floating-point number?

In the IEEE 754 representation `x = (−1)^s × 1.m × 2^e`, the mantissa `m` encodes the fractional part after the implicit leading `1`. It determines the *precision* of the representation: more mantissa bits means finer resolution between consecutive representable values.

---

### Q3. What happens when a number is too large to be represented?

**Overflow** occurs: the number exceeds the largest representable value for the available exponent range, and the result is set to `±inf`. No exception is raised by default.The computation continues silently with infinity.

---

### Q4. Why is float16 more unstable than float32?

float16 allocates only 5 bits to the exponent (vs. 8 in float32) and only 10 bits to the mantissa (vs. 23 in float32). The narrower exponent range means overflow and underflow occur at far more moderate values, and the coarser mantissa means rounding errors are larger and accumulate faster across chained operations.

---

### Q5. Why do machine learning models often not use float64?

float64 uses 8 bytes per value versus 4 for float32, doubling memory consumption, which is a severe bottleneck when model parameters and activations must fit in GPU memory. Additionally, modern GPU hardware is optimised for float32 (and lower), so float64 arithmetic is significantly slower. The extra precision rarely improves model quality enough to justify these costs.

---

### Q6. Why does reducing precision improve speed and memory, and when does it become problematic for training?

Fewer bytes per value means more parameters fit in GPU memory and arithmetic units can process more values per clock cycle . It becomes problematic during training because gradient accumulation, batch normalisation, and loss scaling are sensitive to small numerical errors: rounding noise in float16 can cause gradients to vanish (rounded to zero) or explode (overflow to inf), destabilising or crashing the optimisation process entirely.

---

### Q7. Why is bfloat16 generally more numerically stable than float16, despite both using 16 bits?

bfloat16 preserves the full 8-bit exponent of float32, giving it the same dynamic range — it can represent numbers from roughly `1.2×10⁻³⁸` to `3.4×10³⁸`. float16 uses only a 5-bit exponent, restricting its range to approximately `6×10⁻⁸` to `6.5×10⁴`. Both have reduced mantissa precision relative to float32, but bfloat16's wider exponent range makes overflow and underflow far less likely — the failure modes most catastrophic for training.

---

### Q8. Why is lower precision safer for inference than training?

During inference the model weights are fixed and only a single forward pass is computed. Small perturbations from reduced precision affect individual output values slightly but do not compound. During training, errors accumulate iteratively: gradients are computed, accumulated over batches, and used to update weights at every step, so rounding noise builds up across thousands of iterations and can systematically destabilise the optimisation trajectory.

---

## Section 5 — Numerical Stability Experiments

### Q9. Experiment 1 — Loss of precision

**Output:**
```
[float32]
  (a + b) + c = 1.0
  a + (b + c) = 0.0

[float64]
  (a + b) + c = 1.0
  a + (b + c) = 1.0

[pure Python]
  (a + b) + c = 1.0
  a + (b + c) = 1.0
```

**Explanation:**

In float32, `(a + b) + c` evaluates as `(1e8 − 1e8) + 1 = 0 + 1 = 1.0` ✓

But `a + (b + c)` first computes `b + c = −1e8 + 1`. float32 has only ~7 significant decimal digits of precision; relative to `1e8`, the value `1.0` falls below the representable resolution (machine epsilon × 1e8 ≈ 11.9 in float32). So `b + c` rounds back to `−1e8`, and `a + (b + c) = 0.0` — the `+1` is silently lost.

This demonstrates that **addition is not associative in floating-point arithmetic**. float64 and pure Python (which also uses float64 internally) both have enough precision to represent `−1e8 + 1` correctly.

---

### Q10. Why is `0.1 + 0.2 == 0.3` false?

**Output:**
```
x == y  →  False
x       →  0.30000000000000004
y       →  0.3
Difference → 5.55e-17
```

**Explanation:**

Neither `0.1` nor `0.2` has an exact finite binary representation. Both are stored as rounded approximations, and their sum accumulates two independent rounding errors. The value `0.3` is rounded independently from its own decimal-to-binary conversion. These two approximations differ by ~5.55×10⁻¹⁷, so `==` returns `False`.

---

### Q11. Overflow and underflow with `np.exp`

**Output:**
```
np.exp(1000)   = inf
np.exp(-1000)  = 0.0
```

**Explanation:**

- `np.exp(1000)` **overflows**: e¹⁰⁰⁰ ≈ 5×10⁴³⁴, which exceeds the maximum representable float64 value (~1.8×10³⁰⁸). The result is set to `inf`. NumPy raises a `RuntimeWarning` but does not halt execution.
- `np.exp(-1000)` **underflows**: e⁻¹⁰⁰⁰ ≈ 5×10⁻⁴³⁵, smaller than the smallest positive float64 (~5×10⁻³²⁴). It is flushed to `0.0`. No warning is raised for underflow by default.

Both failures are silent. In a larger computation (e.g. a softmax), the propagated `inf` or `0.0` will produce `nan` results with no obvious indication of where the error originated.

---

### Q12. Why is `sqrt(x+1) - sqrt(x)` numerically unstable?

**Output:**
```
sqrt(1e8 + 1) - sqrt(1e8) = 5.000000055588316e-05
```

**Explanation:**

When `x = 1e8`, both `sqrt(x+1)` and `sqrt(x)` round to values very close to `10000.0`. They share nearly all their significant bits, so their difference leaves only a few low-order bits, which are dominated by rounding error. This is **catastrophic cancellation**: the result retains very few correct significant digits.

---

## Section 6 — Softmax: A Case Study

### Q13. What goes wrong ?

`np.exp(1000)`, `np.exp(1001)`, and `np.exp(1002)` all **overflow** to `inf`. The denominator becomes `inf + inf + inf = inf`, and each element is `inf / inf = nan`. The result is `[nan, nan, nan]`. Completely unusable.

---

### Q14. Softmax by hand for `[1, 2, 3]`

Given **x = [1, 2, 3]**:

| i | xᵢ | exp(xᵢ) | softmax(xᵢ) |
|---|-----|---------|-------------|
| 0 | 1 | e¹ ≈ 2.718 | 2.718 / 30.193 ≈ **0.0900** |
| 1 | 2 | e² ≈ 7.389 | 7.389 / 30.193 ≈ **0.2447** |
| 2 | 3 | e³ ≈ 20.086 | 20.086 / 30.193 ≈ **0.6652** |

Sum of exp = 30.193. Sum of softmax = 1.0 ✓

```
softmax([1, 2, 3]) = [0.09003057, 0.24472847, 0.66524096]
```

---

### Q15. Naive vs stable vs PyTorch softmax on `[1000, 1001, 1002]`

```python
def stable_softmax(x):
    z = x - np.max(x)
    return np.exp(z) / np.sum(np.exp(z))

# Naive:   [nan  nan  nan]
# Stable:  [0.09003057  0.24472847  0.66524096]
# PyTorch: [0.09003057  0.24472847  0.66524096]  (torch.softmax)
```

The naive implementation overflows and produces `nan`. Both the stable implementation and PyTorch's `torch.softmax` correctly return the same probabilities as on `[1, 2, 3]` because softmax is shift-invariant.

---

### Q16. Why does subtracting the maximum fix the problem?

Subtracting `max(x)` shifts all inputs so the largest becomes `0` and all others are ≤ 0. Therefore `exp(zᵢ) ∈ (0, 1]` — overflow is impossible.

The operation is mathematically neutral because:

$$\text{softmax}(x - c)_i = \frac{e^{x_i - c}}{\sum_j e^{x_j - c}} = \frac{e^{x_i} \cdot e^{-c}}{\sum_j e^{x_j} \cdot e^{-c}} = \frac{e^{x_i}}{\sum_j e^{x_j}} = \text{softmax}(x)_i$$

The constant `e^{−c}` cancels in numerator and denominator, leaving the result unchanged. Only the numerical behaviour changes: values that would overflow to `inf` now stay safely in `(0, 1]`. PyTorch's internal implementation applies the same trick.
