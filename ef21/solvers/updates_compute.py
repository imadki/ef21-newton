"""Allocation-free numerical kernels shared by trackers and MPI aggregation.

No fastmath: each entry retains the original multiply-then-add order. Inputs
are validated by the Python callers. Warm these kernels outside benchmark
timers with ``warm_update_kernels``.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def add_sparse(aggregate, indices, values, weight):
  d = aggregate.shape[1]
  for i in range(len(indices)):
    index = indices[i]
    aggregate[index // d, index % d] += weight * values[i]


@njit(cache=True)
def add_sparse_symmetric(aggregate, indices, values, weight):
  """Apply lower-triangle entries to both halves, with each diagonal once."""
  d = aggregate.shape[1]
  for i in range(len(indices)):
    index = np.int64(indices[i])
    row, col = index // d, index % d
    value = weight * values[i]
    aggregate[row, col] += value
    if row != col:
      aggregate[col, row] += value


@njit(cache=True)
def symmetric_sparse_positions(indices, values, bits, dimension):
  """O(K+d) exact structural/bitwise symmetry check on sorted sparse entries.

  Row cursors match each lower entry against its upper mirror. They move
  monotonically, so no full transpose, dense matrix or sorting is needed.
  An asymmetric/unequal mirror returns no shortcut, without changing values.
  """
  starts = np.zeros(dimension + 1, dtype=np.int64)
  lower, upper, diagonal = 0, 0, 0
  for pos in range(len(indices)):
    index = np.int64(indices[pos])
    row, col = index // dimension, index % dimension
    starts[row + 1] += 1
    if not np.isfinite(values[pos]):
      return False, np.empty((2, 0), dtype=np.int64)
    lower += int(row > col)
    upper += int(row < col)
    diagonal += int(row == col)
  if lower != upper:
    return False, np.empty((2, 0), dtype=np.int64)
  for row in range(dimension):
    starts[row + 1] += starts[row]
  cursors = starts[:-1].copy()
  selected = np.empty((2, lower + diagonal), dtype=np.int64)
  count = 0
  for pos in range(len(indices)):
    index = np.int64(indices[pos])
    row, col = index // dimension, index % dimension
    if row < col:
      continue
    if row > col:
      mirror = col * dimension + row
      pointer = cursors[col]
      while pointer < starts[col + 1] and indices[pointer] < mirror:
        pointer += 1
      if pointer == starts[col + 1] or indices[pointer] != mirror or bits[pointer] != bits[pos]:
        return False, np.empty((2, 0), dtype=np.int64)
      cursors[col] = pointer + 1
      selected[1, count] = pointer
    else:
      selected[1, count] = pos
    selected[0, count] = pos
    count += 1
  return True, selected


@njit(cache=True)
def lower_ordinals_to_indices(ordinals, dimension):
  """Invert the integer row-major triangular index, without floating sqrt."""
  indices = np.empty(len(ordinals), dtype=np.uint32)
  row = 0
  for pos in range(len(ordinals)):
    ordinal = np.int64(ordinals[pos])
    while (row + 1) * (row + 2) // 2 <= ordinal:
      row += 1
    col = ordinal - row * (row + 1) // 2
    indices[pos] = row * dimension + col
  return indices


@njit(cache=True)
def clear_sparse(matrix, indices):
  d = matrix.shape[1]
  for index in indices:
    matrix[index // d, index % d] = 0.


@njit(cache=True)
def pack_lower(matrix, values):
  position = 0
  for row in range(len(matrix)):
    for column in range(row + 1):
      values[position] = matrix[row, column]
      position += 1


@njit(cache=True)
def add_lower(aggregate, values, weight):
  position = 0
  for row in range(len(aggregate)):
    for column in range(row + 1):
      value = weight * values[position]
      aggregate[row, column] += value
      if column != row:
        aggregate[column, row] += value
      position += 1


def warm_update_kernels():
  """Compile the float64/uint32 variants used by workers and aligned frames."""
  matrix = np.zeros((2, 2))
  indices = np.array([0, 3], dtype=np.uint32)
  values = np.ones(2)
  add_sparse(matrix, indices, values, 1.)
  add_sparse_symmetric(matrix, indices, values, 1.)
  symmetric_sparse_positions(indices, values, values.view(np.uint64), 2)
  lower_ordinals_to_indices(np.array([0, 2], dtype=np.uint32), 2)
  clear_sparse(matrix, indices)
  packed = np.empty(3)
  pack_lower(matrix, packed)
  add_lower(matrix, packed, 1.)
