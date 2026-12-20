scipy.optimize による大域最適化
====================================

ここでは、scipy.optimize の大域最適化ルーチンを呼び出す ``global_search`` を用いて、Himmelblau関数の最小点を探索する方法について説明します。
Himmelblau関数は同じ関数値を持つ4つの最小点を持ちます。Nelder-Mead法 (:doc:`minsearch`) のような局所探索では、初期値に応じてそのうちの1つだけが得られます。
ここでは、見つかった局所最小点をすべて報告する shgo (simplicial homology global optimization) 法を用いて、1回の実行で4つの最小点を求めます。
具体的な計算手順は以下の通りです。

1. 入力ファイルを用意する

   入力パラメータをTOML形式で記述した入力ファイルを作成します。

2. メインプログラムを実行する

   ``odatse`` コマンドを用いて計算を実行し、最適化問題を解きます。


サンプルファイルの場所
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

サンプルファイルは ``sample/analytical/global_search`` にあります。
フォルダには以下のファイルが格納されています。

- ``input.toml``

  メインプログラムの入力ファイル

- ``do.sh``

  本チュートリアルを一括計算するために準備されたスクリプト

また、計算結果を可視化するために ``sample/analytical/minsearch`` フォルダ内の ``plot.py`` を利用します。

``global_search`` の実行には `scipy <https://docs.scipy.org/doc/scipy/reference>`_ が必要です。インストールされていない場合は、あらかじめインストールしてください。

.. code-block::

   $ python3 -m pip install scipy


入力ファイルの説明
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

メインプログラム用の入力ファイル ``input.toml`` を作成します。記述方法の詳細については「入力ファイル」の項を参照してください。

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


``[base]``, ``[solver]``, ``[runner]`` セクションの内容は Nelder-Mead法による探索 (``minsearch``) の場合と同じです。

``[algorithm]`` セクションでは、使用するアルゴリズムとその設定をします。

- ``name`` は使用するアルゴリズムの名前です。このチュートリアルでは ``global_search`` を指定します。

- ``seed`` は乱数の初期値を指定します。shgo 法は決定論的な手法で乱数を使用しません。 ``seed`` は確率的な手法 (差分進化法および dual annealing) で使われます。

``[algorithm.param]`` セクションでは、探索するパラメータの範囲を指定します。

- ``min_list`` と ``max_list`` はそれぞれ探索範囲の最小値と最大値を指定します。これらは探索領域の境界として scipy に渡されます。初期値 (``initial_list``) は不要です。

``[algorithm.global_search]`` セクションでは、最適化手法とそのハイパーパラメータを指定します。

- ``method`` は最適化手法の名前です。 ``"DE"`` (差分進化法、デフォルト)、 ``"shgo"``、 ``"direct"``、 ``"dual_annealing"`` が利用できます。

- それ以外のパラメータは、 ``method`` で選んだ scipy のルーチンにそのまま渡されます。ここでは、shgo が単体複体を構成するためのサンプリング点の数を ``n`` で、サンプリング点の生成方法を ``sampling_method`` で指定しています (``"sobol"`` は Sobol' 列を用います)。

詳細は「入力ファイル」の章および :doc:`../algorithm/global_search` を参照してください。


計算の実行
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

最初にサンプルファイルが置いてあるフォルダへ移動します。(以下では、ODAT-SE パッケージをダウンロードしたディレクトリの直下にいることを仮定します。)

.. code-block::

    $ cd sample/analytical/global_search

メインプログラムを実行します。計算時間は通常のPCで数秒程度で終わります。

.. code-block::

    $ odatse input.toml | tee log.txt

実行すると、以下のような出力がされます。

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

``iteration`` の行の ``x`` と ``fun`` は、その時点までに見つかった最良点と、その点での関数値です。
同じ内容が ``output/0/IterationData.txt`` に出力されます。
最終的に推定されたパラメータは ``output/res.txt`` に出力されます。今の場合、

.. code-block::

    fx = 1.6995006417331968e-15
    x1 = 3.0000000060860903
    x2 = 1.9999999907480994

が得られます。

shgo 法の場合は、見つかったすべての局所最小点の一覧が ``output/0/LocalMinimaData.txt`` にも出力されます。
各行には、番号、変数の値、目的関数の値が、目的関数の値の昇順で書き出されます。

.. code-block::

    #no x1 x2 R-factor
    0 3.0000000060860903 1.9999999907480994 1.6995006417331968e-15
    1 -2.8051180946358096 3.131312514379455 2.5585005805704505e-15
    2 3.584428331081698 -1.848126526193364 4.440853691557752e-15
    3 -3.779310259129954 -3.2831860050988233 8.096039136172363e-15

Himmelblau関数の4つの最小点 ``(3, 2)``, ``(-2.805, 3.131)``, ``(3.584, -1.848)``, ``(-3.779, -3.283)`` が1回の実行で求められたことが分かります。
末尾の桁は scipy のバージョンによって異なる場合があります。

.. note::
   どの局所最小点が見つかるかは、サンプリング点の数 ``n`` に依存します。
   ``n`` が小さすぎると一部の最小点を見落とします。一方、異なる点から始めた局所最適化が同じ最小点に収束し、同じ最小点が複数回出力されることもあります。
   ご自身の問題に適用する際には、 ``n`` を変えて最小点の一覧が変わらないことを確認することをお勧めします。

なお、以下で説明する可視化も含めて、 ``do.sh`` を使って一括で実行することもできます。

.. code-block::

    $ sh do.sh


計算結果の可視化
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``output/0/LocalMinimaData.txt`` に出力された最小点は、 ``sample/analytical/minsearch/plot.py`` を用いて Himmelblau関数の等高線の上にプロットできます。

.. code-block::

    $ python3 ../minsearch/plot.py --xcol=1 --ycol=2 --format="o" --output=output/res.pdf output/0/LocalMinimaData.txt

上記を実行すると ``output/res.pdf`` が作成されます。

.. figure:: ../../../common/img/res_global_search.*

   shgo 法で見つかった局所最小点を青い点で示す。黒線は Himmelblau関数の等高線を表す。

目的関数を評価したすべての点は ``output/0/History_FunctionCall.txt`` に記録されています。


他の手法と MPI 並列
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``[algorithm.global_search]`` セクションの ``method`` を変更し、ハイパーパラメータを対応する scipy のルーチンのものに置き換えると、他の手法を試すことができます。例えば、差分進化法を使う場合は次のように指定します。

.. code-block::

    [algorithm.global_search]
    method = "DE"
    popsize = 15
    maxiter = 100

差分進化法、direct、dual annealing は最小点を1つだけ返し、 ``LocalMinimaData.txt`` は出力されません。

差分進化法と shgo では、MPI で実行すると目的関数の評価が各 MPI プロセスに分散されます。

.. code-block::

    $ mpiexec -np 4 odatse input.toml

並列化の詳細や各手法の注意点は :doc:`../algorithm/global_search` を参照してください。
