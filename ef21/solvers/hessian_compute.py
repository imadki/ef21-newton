import numpy as np
from numba import njit


@njit(cache=True)
def sparse_dense_hessian(indptr, indices, data, weights, dimension):
  result = np.zeros((dimension, dimension))
  for row in range(len(weights)):
    for first in range(indptr[row], indptr[row + 1]):
      col = indices[first]
      value = weights[row] * data[first]
      for second in range(indptr[row], first + 1):
        result[col, indices[second]] += value * data[second]
  for first in range(dimension):
    for second in range(first):
      result[second, first] = result[first, second]
  return result


@njit(cache=True)
def binary_pair_index(indptr, indices, dimension):
  """CSR mapping: lower-triangle entry -> contributing samples, in row order."""
  counts = np.zeros(dimension * (dimension + 1) // 2, dtype=np.int64)
  for row in range(len(indptr) - 1):
    for first in range(indptr[row], indptr[row + 1]):
      col = indices[first]
      offset = col * (col + 1) // 2
      for second in range(indptr[row], first + 1):
        counts[offset + indices[second]] += 1
  offsets = np.empty(len(counts) + 1, dtype=np.int64)
  offsets[0] = 0
  for entry in range(len(counts)):
    offsets[entry + 1] = offsets[entry] + counts[entry]
  samples = np.empty(offsets[-1], dtype=np.int32)
  positions = offsets[:-1].copy()
  for row in range(len(indptr) - 1):
    for first in range(indptr[row], indptr[row + 1]):
      col = indices[first]
      offset = col * (col + 1) // 2
      for second in range(indptr[row], first + 1):
        entry = offset + indices[second]
        samples[positions[entry]] = row
        positions[entry] += 1
  return offsets, samples


@njit(cache=True)
def _group_binary_supports(offsets, samples):
  """Share identical row lists when this saves additions and fits the original cache size."""
  if samples.size == 0:
    return offsets, samples, None
  group_by_hash = {}
  representatives = []
  pair_groups = np.empty(len(offsets) - 1, dtype=np.intp)
  sample_count = 0
  for pair in range(len(pair_groups)):
    rows = samples[offsets[pair]:offsets[pair + 1]]
    # FNV-1a over row indices. Store a representative, not a copy of every list.
    fingerprint = np.uint64(14695981039346656037)
    for row in rows:
      fingerprint = (fingerprint ^ np.uint64(row)) * np.uint64(1099511628211)
    if fingerprint in group_by_hash:
      group = group_by_hash[fingerprint]
      other = representatives[group]
      if not np.array_equal(rows, samples[offsets[other]:offsets[other + 1]]):
        # A hash collision can only disable the optimization.
        return offsets, samples, None
    else:
      group = len(representatives)
      group_by_hash[fingerprint] = group
      representatives.append(pair)
      sample_count += len(rows)
    pair_groups[pair] = group

  packed_bytes = ((len(representatives) + 1) * offsets.itemsize
                  + sample_count * samples.itemsize + pair_groups.nbytes)
  if sample_count == samples.size or packed_bytes > offsets.nbytes + samples.nbytes:
    return offsets, samples, None

  group_offsets = np.empty(len(representatives) + 1, dtype=offsets.dtype)
  group_samples = np.empty(sample_count, dtype=samples.dtype)
  group_offsets[0] = 0
  for group, pair in enumerate(representatives):
    rows = samples[offsets[pair]:offsets[pair + 1]]
    start = group_offsets[group]
    group_offsets[group + 1] = start + len(rows)
    group_samples[start:start + len(rows)] = rows
  return group_offsets, group_samples, pair_groups


@njit(inline='always')
def _support_mean(offsets, samples, weights, entry):
  total = 0.0
  for index in range(offsets[entry], offsets[entry + 1]):
    total += weights[samples[index]]
  return total / len(weights)


@njit(cache=True)
def binary_indexed_hessian(offsets, samples, weights, dimension, l2, pair_groups=None):
  """Accumulate current weights in sample order, then apply ridge to the diagonal."""
  if pair_groups is not None:
    means = np.empty(len(offsets) - 1)
    for group in range(len(means)):
      means[group] = _support_mean(offsets, samples, weights, group)

  result = np.empty((dimension, dimension))
  entry = 0
  for first in range(dimension):
    for second in range(first + 1):
      if pair_groups is None:
        value = _support_mean(offsets, samples, weights, entry)
      else:
        value = means[pair_groups[entry]]
      if first == second:
        value += l2
      result[first, second] = value
      result[second, first] = value
      entry += 1
  return result


@njit(cache=True)
def mirror_lower(matrix):
  for first in range(matrix.shape[0]):
    for second in range(first):
      matrix[second, first] = matrix[first, second]
  return matrix
