"""Enumerate single and double deletions and format their invariants."""


def deletion_survey(arrangement, indices=None, *, pairs=True, skip_free=True,
                    extended=False):
    r"""Survey the single and double deletions of this arrangement.

    This is the structured form of the "list all minus-two" sweeps that the
    notebooks run: for each hyperplane ``H_i`` it records the deletion
    ``A \setminus \{H_i\}`` and the restriction ``A^{H_i}``, and then, unless
    the single deletion is already free, every pair deletion
    ``A \setminus \{H_i, H_j\}`` with ``j > i``.

    INPUT:

    - ``indices`` -- hyperplanes to survey; defaults to all of them.
    - ``pairs`` -- if ``False``, stop after the single deletions.
    - ``skip_free`` -- if ``True`` (the default, matching the notebooks), do
      not expand the pairs under an ``H_i`` whose single deletion is free.
    - ``extended`` -- also record, for each pair, the localisation
      ``A_{ij}`` and the two iterated restrictions ``A_i^j`` and ``A_j^i``
      together with their multi-arrangement degrees.  This is markedly
      slower, so it is off by default.

    OUTPUT:

    A list of dicts, one per surveyed ``i``, with keys ``index``,
    ``deletion_degrees``, ``deletion_class``, ``deletion_is_free``,
    ``restriction_degrees``, ``restriction_is_free``,
    ``restriction_class`` and ``pairs`` -- itself a list of dicts keyed by
    ``indices``, ``degrees`` and ``class`` (plus the extended fields when
    requested).

    Pass the result to :meth:`format_deletion_survey` for the printed form.
    """
    if indices is None:
        indices = range(arrangement.num_planes)

    records = []
    for i in indices:
        i = int(i)
        deletion = arrangement.deletion([i])
        restriction = arrangement.restriction(i)
        record = {
            'index': i,
            'deletion_degrees': deletion.degrees(),
            'deletion_class': deletion.freeness_class(),
            'deletion_is_free': bool(deletion.is_free),
            'restriction_degrees': restriction.degrees(),
            'restriction_is_free': bool(restriction.is_free),
            'restriction_class': restriction.freeness_class(),
            'pairs': [],
        }

        if pairs and not (skip_free and deletion.is_free):
            for j in range(i + 1, arrangement.num_planes):
                Bij = arrangement.deletion([i, j])
                entry = {
                    'indices': (i, j),
                    'degrees': Bij.degrees(),
                    'class': Bij.freeness_class(),
                }
                if extended:
                    # Note the index shift: after deleting H_i the remaining
                    # hyperplanes are renumbered, so H_j becomes H_{j-1}.
                    # ``deletion`` is A \ {H_i}, already computed above.
                    A_ij = deletion.restriction(j - 1)
                    A_ji = arrangement.deletion([j]).restriction(i)
                    entry.update({
                        'localisation_degrees': arrangement.localisation([i, j]).degrees(),
                        'restriction_ij_degrees': A_ij.degrees(),
                        'restriction_ji_degrees': A_ji.degrees(),
                        'multi_restriction_ij_degrees':
                            A_ij.compute_multi_minimal_generators().degrees(),
                        'multi_restriction_ji_degrees':
                            A_ji.compute_multi_minimal_generators().degrees(),
                    })
                record['pairs'].append(entry)

        records.append(record)
    return records


def format_deletion_survey(records) -> str:
    r"""Render :meth:`deletion_survey` output as text."""
    out = []
    for record in records:
        i = record['index']
        out.append(f"\nLooking at {i}-th plane")
        out.append(
            f"  del {i}: {record['deletion_class']}, degrees = {record['deletion_degrees']}"
        )
        out.append(
            f"  Res to {i}: free? {record['restriction_is_free']}, "
            f"{record['restriction_degrees']}, {record['restriction_class']}"
        )
        if not record['pairs']:
            if record['deletion_is_free']:
                out.append(f"  del {i} is free -- pairs not expanded")
            continue
        for entry in record['pairs']:
            out.append(
                f"  {entry['class']}: del {entry['indices']} degrees {entry['degrees']}"
            )
            if 'localisation_degrees' in entry:
                out.append(
                    f"      localisation {entry['localisation_degrees']}"
                )
                out.append(
                    f"      restriction  A_i^j {entry['restriction_ij_degrees']}"
                    f"  A_j^i {entry['restriction_ji_degrees']}"
                )
                out.append(
                    f"      multi-restr. A_i^j {entry['multi_restriction_ij_degrees']}"
                    f"  A_j^i {entry['multi_restriction_ji_degrees']}"
                )
    return "\n".join(out)
