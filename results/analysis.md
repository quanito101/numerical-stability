# Analysis: Effect of Numerical Precision on wav2vec2 Representations

## Experimental Setup

I extracted word-level representations from the ru-fr_interference corpus
(19 speakers, 12 target words, up to 6 repetitions per speaker per word)
using `facebook/wav2vec2-base` with mean pooling over the last hidden layer.
This yielded **77179 distance pairs**
(3415 intra-speaker, 73764 inter-speaker)
computed using cosine distance.

Representations were converted from the float64 reference to float32, float16,
and int8 (custom per-dimension min-max affine quantisation). Distances were
recomputed from each converted representation set.

## Distance Structure

| Precision | Intra mean | Inter mean | Ratio | Δ ratio vs float64 |
|-----------|-----------|-----------|-------|-------------------|
| float64 (ref) | 0.219802 | 0.277273 | 0.792727 | — |
| float32 | 0.219802 | 0.277273 | 0.792727 | 0.00e+00 |
| float16 | 0.219802 | 0.277274 | 0.792727 | 0.00e+00 |
| int8    | 0.219815 | 0.277288 | 0.792730 | 3.00e-06 |

The intra/inter ratio stays at **0.7927** across all precision
levels. Intra-speaker distances are consistently lower than inter-speaker distances,
meaning the model reliably separates speakers regardless of the precision used.

## Computational Impact

| Precision | File size | Distance computation |
|-----------|----------|---------------------|
| float64 | 4.36 MB | 0.134s |
| float32 | 3.73 MB | 0.118s |
| float16 | 1.86 MB | 0.086s |
| int8    | 0.97 MB | 0.077s |

int8 requires **4.5x less disk space**
than float64 while being **1.7x faster**
to compute distances over.

## Discussion

The central question of this exercise was whether reducing numerical precision
merely perturbs the values, or fundamentally alters the structure of the
representation space. The results give a clear answer: **precision reduction
only perturbs the values**.

The intra/inter-speaker distance ratio remains stable at
0.7927 across all four precision levels. Even int8
quantisation, which reduces each 64-bit float to a single byte, does not
change this ratio. The relative ordering between intra- and inter-speaker
distances is fully preserved: speakers are always more similar to themselves
than to other speakers when pronouncing the same word, regardless of precision.

The absolute deviations from the float64 reference are negligible: the largest
intra-mean deviation across all levels is
1.26e-05,
which is well below any threshold that would affect a scientific conclusion.
float32 and float16 are essentially identical to float64 for this task.

From a practical standpoint, these results suggest that **low-precision
representations are acceptable for large-scale speech processing analysis**,
at least for tasks involving cosine distance comparisons between speaker
representations. The memory and speed gains are substantial: int8 uses
4.5x less space, and the
scientific conclusions are unaffected.

However, caution is warranted in other contexts. The stability observed here
reflects properties of this specific task (speaker-level mean pooling,
cosine distance). Tasks that rely on fine-grained phonetic distinctions or
absolute distance values rather than relative orderings may be more sensitive
to quantisation error. For deployment in production systems, float16 or
bfloat16 offer the best trade-off: meaningful efficiency gains with virtually
no loss of numerical fidelity compared to float32.
