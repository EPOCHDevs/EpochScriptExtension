# Contributing

Anyone can open a pull request. An administrator reviews and merges it.

For a new transform, open an issue first. Say what it computes and which library computes it.

## What a transform needs

* **An established library does the maths.** It should be widely used, maintained by more than one person
  and released under a permissive licence such as BSD, MIT or Apache 2.0. This package connects
  libraries to EpochScript. It does not implement statistics of its own.
* **A metadata file and a model**, as the README's "Add a model" describes.
* **Tests of the code you wrote**: which options it refuses, which rows go into a window, what happens to
  missing rows, and the names and types of the outputs. Do not test the library's numbers.

A model computes from the inputs it is given. It must not open network connections, start programs, or
read or write files.

## Changing an existing transform

Studies depend on a transform's id, inputs, outputs and options. Say in the pull request if any of them, or
the numbers, would change.

## What happens after a merge

Epoch runs a chosen version of this package, so merging a change does not put it into production.

By contributing, you agree that your work is released under the [Apache License 2.0](LICENSE).
