Global optimization by scipy.optimize
=======================================

In this section, we will explain how to find the minima of Himmelblau function using ``global_search``, which calls the global optimization routines of scipy.optimize.
Himmelblau function has four minima with the same function value. A local search such as the Nelder-Mead method (:doc:`minsearch`) reaches only one of them, depending on the initial value.
Here we use the shgo (simplicial homology global optimization) method, which reports all the local minima it finds, and obtain the four minima in a single run.
The specific calculation procedure is as follows.

1. Preparation of an input file

   Prepare an input file that describes parameters in TOML format.

2. Run the main program

   Run the calculation using the ``odatse`` command to solve the minimization problem.


Location of the sample files
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The sample files are located in ``sample/analytical/global_search``.
The following files are stored in the folder.

- ``input.toml``

  Input file of the main program.

- ``do.sh``

  Script prepared for running all the calculations of this tutorial.

In addition, ``plot.py`` in the ``sample/analytical/minsearch`` folder is used to visualize the result.

``global_search`` requires `scipy <https://docs.scipy.org/doc/scipy/reference>`_. Install it beforehand if it is not available.

.. code-block::

   $ python3 -m pip install scipy


Input file
~~~~~~~~~~~~~~~~~~~

In this section, we will prepare the input file ``input.toml`` for the main program.
The details of ``input.toml`` can be found in the ``input file`` section of the manual.

.. code-block::

    [base]
    dimension = 2
    output_dir = "output"

    [solver]
    name = "analytical"
    function_name = "himmelblau"

    [runner]
    [runner.log]
    interval = 20

    [algorithm]
    name = "global_search"
    seed = 12345

    [algorithm.param]
    min_list = [-6.0, -6.0]
    max_list = [ 6.0,  6.0]

    [algorithm.global_search]
    method = "shgo"
    n = 256
    sampling_method = "sobol"


The contents of ``[base]``, ``[solver]``, and ``[runner]`` sections are the same as those for the search by the Nelder-Mead method (``minsearch``).

``[algorithm]`` section specifies the algorithm to use and its settings.

- ``name`` is the name of the algorithm you want to use. In this tutorial we will use ``global_search``.

- ``seed`` specifies the initial input of random number generator. The shgo method is deterministic and does not use random numbers; ``seed`` is used by the stochastic methods (differential evolution and dual annealing).

``[algorithm.param]`` section specifies the range of parameters to search.

- ``min_list`` and ``max_list`` specify the minimum and maximum values of the search range, respectively. They are passed to scipy as the bounds of the search region. An initial value (``initial_list``) is not needed.

``[algorithm.global_search]`` section specifies the optimization method and its hyperparameters.

- ``method`` is the name of the optimization method. ``"DE"`` (differential evolution, default), ``"shgo"``, ``"direct"``, and ``"dual_annealing"`` are available.

- The other parameters are passed as they are to the scipy routine selected by ``method``. Here, ``n`` is the number of sampling points from which shgo builds the simplicial complex, and ``sampling_method`` chooses how they are generated (``"sobol"`` uses the Sobol' sequence).

For details, see the "Input file" chapter and :doc:`../algorithm/global_search`.


Calculation execution
~~~~~~~~~~~~~~~~~~~~~~

First, move to the folder where the sample files are located. (We assume that you are directly under the directory where you downloaded this software.)

.. code-block::

   $ cd sample/analytical/global_search

Then, run the main program. The computation time takes only a few seconds on a normal PC.

.. code-block::

   $ odatse input.toml | tee log.txt

The standard output will be seen as follows.

.. code-block::

    name            : global_search
    seed            : 12345
    param.min_list  : [-6.0, -6.0]
    param.max_list  : [6.0, 6.0]
    global_search.method: shgo
    global_search.n : 256
    global_search.sampling_method: sobol
    iteration 0: best x=[ 6. -6.], fun=1585.9999999999711
    ...
    iteration 31: best x=[3.00000001 1.99999999], fun=1.6995006417331968e-15
    end of run

``x`` and ``fun`` in the ``iteration`` lines are the best point found so far and the function value at that point.
The same information is written to ``output/0/IterationData.txt``.
The final estimated parameters are written to ``output/res.txt``.
In the current case, the following result will be obtained:

.. code-block::

    fx = 1.6995006417331968e-15
    x1 = 3.0000000060860903
    x2 = 1.9999999907480994

For the shgo method, the list of all the local minima found is also written to ``output/0/LocalMinimaData.txt``.
Each line contains the index, the values of the variables, and the value of the objective function, sorted in ascending order of the objective function.

.. code-block::

    #no x1 x2 R-factor
    0 3.0000000060860903 1.9999999907480994 1.6995006417331968e-15
    1 -2.8051180946358096 3.131312514379455 2.5585005805704505e-15
    2 3.584428331081698 -1.848126526193364 4.440853691557752e-15
    3 -3.779310259129954 -3.2831860050988233 8.096039136172363e-15

It is seen that the four minima of Himmelblau function, ``(3, 2)``, ``(-2.805, 3.131)``, ``(3.584, -1.848)``, and ``(-3.779, -3.283)``, are obtained in a single run.
The last digits of the values may differ depending on the version of scipy.

.. note::
   Which local minima are found depends on the number of sampling points ``n``.
   If ``n`` is too small, some of the minima are missed; on the other hand, the same minimum may be listed more than once when two local optimizations started from different points converge to it.
   When applying the method to your own problem, it is recommended to change ``n`` and check that the list of the minima does not change.

You may also run everything at once, including the visualization described below, with ``do.sh``.

.. code-block::

   $ sh do.sh


Visualization of calculation results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The minima listed in ``output/0/LocalMinimaData.txt`` can be plotted on top of the contour plot of Himmelblau function by using ``sample/analytical/minsearch/plot.py``.

.. code-block::

    $ python3 ../minsearch/plot.py --xcol=1 --ycol=2 --format="o" --output=output/res.pdf output/0/LocalMinimaData.txt

By executing the above command, ``output/res.pdf`` will be generated.

.. figure:: ../../../common/img/res_global_search.*

   The local minima found by the shgo method are shown by the blue points. The black curves show the contours of the Himmelblau function.

All the points at which the objective function was evaluated are recorded in ``output/0/History_FunctionCall.txt``.


Other methods and MPI parallelization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The other methods can be tried by changing ``method`` in the ``[algorithm.global_search]`` section and replacing the hyperparameters by those of the corresponding scipy routine. For example, differential evolution is used with the following setting:

.. code-block::

    [algorithm.global_search]
    method = "DE"
    popsize = 15
    maxiter = 100

Differential evolution, direct, and dual annealing return a single minimum, and ``LocalMinimaData.txt`` is not written.

For differential evolution and shgo, the evaluations of the objective function are distributed to the MPI processes when the program is run under MPI:

.. code-block::

   $ mpiexec -np 4 odatse input.toml

See :doc:`../algorithm/global_search` for the details of the parallelization and the remarks on each method.
