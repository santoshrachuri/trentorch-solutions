# THE FEATURE STANDARDIZER

Intermediate | data-science | preprocessing | statistics

**Difficulty:** Medium
**Tags:** Data Science, Preprocessing, Statistics

---

### Story

A pricing model standardizes numeric features using training-set
statistics. A bug recomputes the mean and variance from the test batch,
leaking evaluation information. For this task, training statistics are
supplied and must be applied unchanged to the test values.

---

### The Math

Given training mean `mu`, population standard deviation `sigma`, and
test feature values `x_i`:

```
z_i = (x_i - mu) / sigma
```

If `sigma == 0`, every output is `0`. Statistics are never estimated
from the test values.

### Input Format

`values` (list of floats), `mu` (float), `sigma` (float, `>= 0`).

### Output Format

List of standardized values (6 decimal places).

### Constraints

- `1 <= n <= 10^5`, all magnitudes at most `10^9`, `sigma >= 0`.
- Time limit: 1.0 second.

---

### Example

**Input**

```
values = [8, 10, 14], mu = 10, sigma = 2
```

**Output**

```
[-1.000000, 0.000000, 2.000000]
```

**Explanation:** Use the fixed training mean 10 and standard deviation 2
for every test value.
