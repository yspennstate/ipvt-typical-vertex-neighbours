# The neighbours of a typical vertex of the ideal Poisson–Voronoi tessellation

[Paper (PDF)](main.pdf)

Yitzchak Shmalo, December 2026.

DOI: https://doi.org/10.5281/zenodo.24860545

D'Achille, Curien, Enriquez, Lyons and Ünel (Question 7.3 of their paper on ideal Poisson–Voronoi tessellations)
asked for the joint distribution of the neighbouring vertices of a typical vertex of the ideal Poisson–Voronoi
tessellation of hyperbolic space H^d. The paper answers this in every dimension d ≥ 2. By their Proposition 4.4 the
common separation R of a typical vertex from its d+1 ideal nuclei has the Gamma(d+1) law. The paper shows that R is
independent of the directions of these nuclei, whose law is the uniform law on the sphere biased by the volume of the
simplex they span, and that the other nuclei form a Poisson process beyond R. Given the directions, the d+1 edges
point along the outer facet normals of this simplex, and their lengths have an explicit joint survival function, an
integral over the sphere raised to the power −(d+1).

In the plane the three lengths are conditionally independent given R and the directions, with a closed-form survival
function. In dimension three the facet support c satisfies (1−c)/2 ~ Beta(3,5), and one edge has survival function
[1 + q^2(e^{2t} − 1)]^{−4} given q = (1−c)/2. For d ≥ 3 the lengths are not conditionally independent. In every
dimension the length of an edge equals artanh c + artanh c', where c and c' are the supports of its shared facet at
its two ends; this gives a one-dimensional integral for the mean typical edge length, which D'Achille and Thäle
computed in closed form.

## Files

- `main.tex`, `main.pdf`: the paper.
- `code/`: the scripts that recompute every number in Section 8, with their recorded outputs; see `code/README.md`.
  Python 3 with numpy, scipy, sympy and mpmath.

## License

Text: CC BY 4.0. Code: MIT.
