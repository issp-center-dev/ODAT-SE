# user_function — Optimizing a Python function

This sample is a minimal script that applies an ODAT-SE search algorithm to
an objective function written in Python. No solver class has to be written:
the function is handed to the generic `function` solver with
`solver.set_function()`.

It is the starting point when you want to try ODAT-SE on your own function
before packaging it as a solver module.

## Files

| File | Description |
|------|-------------|
| `simple.py` | Defines the objective function, builds the solver, runner and algorithm, and runs the search |
| `input.toml` | Parameters of the search (dimension, algorithm, search range) |

## Problem

The objective function is the mean of the squares of the parameters,

```
f(x) = (x_1^2 + x_2^2) / 2,
```

whose minimum is `f = 0` at `x = (0, 0)`. It is evaluated on a 31 x 31 grid
over `[-6, 6] x [-6, 6]` by the `mapper` algorithm (grid search).

## How to run

ODAT-SE must be installed (see the manual). Then:

```
$ cd sample/user_function
$ python3 simple.py
```

The run finishes in about a second. The dictionary returned by the algorithm
is printed at the end:

```
{'x': [0.0, 0.0], 'fx': 0.0, 'index': 480}
```

(depending on the version of NumPy, the numbers may be shown as
`np.float64(0.0)`). `x` is the best grid point, `fx` the value of the
objective function there, and `index` the index of that point in the grid.

The function value at every grid point is written to `output/ColorMap.txt`.

The grid points can be distributed over MPI processes (`mpi4py` required):

```
$ mpiexec -np 4 python3 simple.py
```

## How to adapt it

- **Your own function**: replace the body of `my_objective_fn`. It receives
  the parameters as a one-dimensional NumPy array and returns a float. Set
  `dimension` in `[base]` and the lists in `[algorithm.param]` to match the
  number of parameters.
- **Another algorithm**: change the import of the algorithm module in
  `simple.py` (for example `odatse.algorithm.min_search` for the Nelder-Mead
  method; this line is already there, commented out) and edit the
  `[algorithm]` sections of `input.toml` accordingly (`minsearch` uses
  `initial_list` instead of `num_list`).

## See also

- The tutorial "Adding a direct problem solver" and the chapter on
  customization in the manual
