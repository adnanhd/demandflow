:title: demandflow
:section: 7
:footer: demandflow 0.1.0
:header: Miscellaneous Information Manual

NAME
====

demandflow - a pull-mode dataflow engine with content-addressed memoization

SYNOPSIS
========

::

   from demandflow import DemandGraph, MemoStore, CachePolicy, ResourcePolicy, Node, Context

DESCRIPTION
===========

Nothing runs unless something demands it.
A ``DemandGraph`` wires functions as nodes, connected by named topics, and has two ways to run them.
``demand(target, **kwargs)`` resolves the graph once, from the target back, computes each node once and caches the
results in a ``MemoStore``, so a later demand that shares a subgraph hits the cache.
``flow()`` is the streaming mode: a source is pulled only when a subscriber demands its output, a node fires once all
its input topics are fresh, and the subscribers then fire.
``flow()`` returns ``True`` while any source emitted and ``False`` once all are exhausted.

demandflow reads no file and no environment variable and has no command.
It needs Python 3.8 or later and one dependency, ``eclipse-zenoh>=1.0``, which is imported only by the ROS2-style
parts, so a graph runs without the zenoh extension.

USAGE
=====

Register functions as nodes and demand a target; only the subgraph it needs runs::

   from demandflow.demand import DemandGraph

   g = DemandGraph()

   @g.compute
   def add(x, y):
       return x + y

   @g.compute
   def double(add):
       return add * 2

   print(g.demand("double", x=3, y=4))    # 14

Pull a stream of values through a node to a subscriber::

   g = DemandGraph()
   data = iter([1, 2, 3])
   g.source("src", out="val", pull=lambda: next(data))

   @g.compute
   def squared(val):
       return val ** 2

   g.subscribe("squared", print)
   while g.flow():
       pass                               # prints 1, 4 and 9

FEATURES
========

Content-addressed memoization
   ``MemoStore`` and a Merkle-style ``node_key`` of a node's name and the hashes of its inputs.

``CachePolicy``
   ``ACCEPT`` uses a cached result when there is one; ``CHECK`` recomputes, compares with the cache and warns on
   divergence, within an absolute tolerance for numbers or by a custom comparator; ``FRESH`` recomputes the demanded
   target and allows upstream hits; ``FORCE`` recomputes everything and ignores every cache.

``ResourcePolicy``
   Exclusive or shared use of a resource, with a capacity, to control concurrency.

``Recurrence``
   Iterative computations such as epoch loops, skipping through the memo what an iteration repeats.

Triggers
   Nodes driven by both data and events.

Relations
   ``@graph.relation`` declares the inputs with ``Annotated[T, Demand(...)]`` and the output with
   ``Annotated[T, Flow("name")]``; ``demand_relation`` resolves them.

Topics
   ``graph.topic(name, schema=..., qos=...)`` gives a topic a schema and a quality of service; ``topic_schema`` is an
   alias.

``NodeInterceptor``
   Hooks before and after the compute of each node and source.

ROS2-style parts
   Nodes, lifecycle nodes, publishers, subscribers, services, actions, timers and executors over the zenoh
   transport.

INSTALLATION
============

::

   pip install -e ".[dev]"      # pytest; ".[docs]" adds sphinx, furo and sphinx-autodoc-typehints

EXIT STATUS
===========

demandflow has no command, so it has no exit status.

DEVELOPMENT
===========

::

   make test       # pytest on tests/, the page test included
   make docs       # write man/demandflow.7 and site/demandflow/index.html from docs/demandflow.rst
   make install    # man/demandflow.7 into PREFIX/share/man/man7, PREFIX being ~/.local unless given

docs/demandflow.rst is the one source of the man page and the site page; pandoc renders both with docs/man.lua and
docs/template.html, and docs/conf.py leaves it out of the Sphinx project, whose pages are the rest of docs/.
A test fails when a committed page differs from what ``make docs`` would write.
demandflow is a library, so it has no binary and no completions.
