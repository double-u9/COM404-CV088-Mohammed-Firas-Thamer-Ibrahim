# Course Alignment

## Lecture 7: Local Binary Patterns

The course defines

$$
LBP_{P,R}=\sum_{p=0}^{P-1}s(g_p-g_c)2^p,\quad
s(z)=\begin{cases}1,&z\geq0\\0,&z<0.\end{cases}
$$

The code samples `P=8` neighbours on a radius `R=1` circle with bilinear interpolation. Its rotation-invariant uniform mapping uses the number of one-bits when the circular transition count `U` is at most two; all other codes map to `P+1`. Thus `P=8` produces ten labels and a ten-bin normalized histogram. This follows Lecture 7 in the course notes, pp. 63–70, and slides 26–36 (especially slides 29–33 and 36).

The LBP code image describes local texture. Each image also receives a normalized histogram from each RGB channel, with 16 bins per channel. Those colour histograms are an implementation choice because the project card requests colour histograms but does not specify channel or binning details.

The lecture defines histogram comparison by

$$
\chi^2(h,g)=\sum_i\frac{(h_i-g_i)^2}{h_i+g_i},
$$

skipping bins where both values are zero. This implementation uses the lecture's formula without an extra one-half factor.

## Lecture 9: Dimensionality Reduction

For gallery feature rows `x_j`, the implementation computes

$$
m=\frac{1}{N}\sum_jx_j,\qquad
C=\frac{1}{N}\sum_j(x_j-m)(x_j-m)^T.
$$

It sorts the eigenvectors `u_i` of `C` by descending eigenvalue and projects both gallery and query features using `z=(x-m)U_M`. The explained-variance ratio is the retained eigenvalue sum divided by `tr(C)`. These are the Lecture 9 equations and choices (course notes, pp. 79–86; slides 49–61). The PCA basis is fit on gallery features only; queries are transformed with that fixed basis, preventing test-query leakage.

PCA maps the 58-D descriptor to each tested size `M = 2, 4, 8, 16, 32, 48, 58`. The project reports Euclidean retrieval in each PCA space. PCA coordinates are not treated as histograms, so χ² is applied only to the original nonnegative histogram descriptor.

## Lecture 11: k-nearest neighbours

Lecture 11 (course notes, pp. 90–92) describes k-NN as storing reference examples and finding the `k` closest samples, typically by Euclidean distance. For this retrieval assignment, the gallery is ranked by distance and the nearest ten items are returned. The χ² ranking is an additional histogram-specific comparison taught in Lecture 7.

## Evaluation meaning

The official project card requests Precision@10 and mAP. For this experiment, relevance is label equality. Precision@10 is the fraction of the first ten results with the query's label. Average precision averages precision at each relevant rank over all relevant gallery images; mAP averages AP over all 500 queries. This uses available class labels as a retrieval proxy, not a clinical similarity judgement.
