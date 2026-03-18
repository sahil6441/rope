"""JSON serialization for rope's internal data structures.

Standard JSON cannot faithfully represent all of the Python types that rope
uses internally:

* JSON has no tuple type — both ``list`` and ``tuple`` map to JSON arrays.
* JSON object keys must be strings — rope's dicts use tuple keys, integer
  keys, and ``None`` keys.

This module provides a versioned encode/decode layer on top of the standard
``json`` library that preserves those distinctions.

Encoding versions
-----------------
``VERSION_1 = 1``
    Tuples and lists are both encoded as JSON arrays.  On decode, all JSON
    arrays become Python ``list`` objects — the tuple/list distinction is
    **not** preserved.  Dicts with non-string keys are still encoded with the
    ``__dict__`` tag so the key types survive the round-trip.

``VERSION_2 = 2``
    Tuples are tagged as ``{"__tuple__": [...]}`` so they are decoded back as
    ``tuple`` objects.  Lists remain plain JSON arrays.  This version gives
    full round-trip fidelity for the types used by rope's object-inference
    database.

Supported Python types (both versions)
---------------------------------------
``None``, ``bool``, ``int``, ``str``, ``list``, ``tuple``,
``dict`` whose keys are any combination of ``str``, ``int``, ``None``, or
``tuple`` (composed of the same supported types).

Any other type raises ``TypeError`` during encoding.

Usage
-----
Simple encode/decode (caller manages the version explicitly)::

    encoded = serialize.encode(value, version=serialize.VERSION_2)
    value   = serialize.decode(encoded, version=serialize.VERSION_2)

Self-describing JSON string (version embedded automatically)::

    text  = serialize.dumps(value)
    value = serialize.loads(text)
"""

import json

__all__ = [
    "VERSION_1",
    "VERSION_2",
    "encode",
    "decode",
    "dumps",
    "loads",
]

# ---------------------------------------------------------------------------
# Public version constants
# ---------------------------------------------------------------------------

VERSION_1 = 1
"""Encoding version where tuples and lists are NOT distinguished."""

VERSION_2 = 2
"""Encoding version where tuples are tagged and survive a round-trip."""

_SUPPORTED_VERSIONS = frozenset({VERSION_1, VERSION_2})

# ---------------------------------------------------------------------------
# Internal tag names
# ---------------------------------------------------------------------------

_TUPLE_TAG = "__tuple__"
_DICT_TAG = "__dict__"

# String keys that, if present in a plain dict, would be misread as internal
# tags during decoding.  Dicts containing these keys are always wrapped with
# the ``__dict__`` tag regardless of their other keys.
_RESERVED_KEYS = frozenset({_TUPLE_TAG, _DICT_TAG})


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def encode(value, version=VERSION_2):
    """Encode *value* to a JSON-serialisable Python object.

    Parameters
    ----------
    value:
        The Python value to encode.  Supported types: ``None``, ``bool``,
        ``int``, ``str``, ``list``, ``tuple``, ``dict``.  Dict keys may be
        ``str``, ``int``, ``None``, or ``tuple`` (composed of supported
        types).
    version:
        Encoding version — ``VERSION_1`` or ``VERSION_2``.

    Returns
    -------
    object
        A value that can be passed directly to ``json.dumps``.

    Raises
    ------
    TypeError
        If *value* (or any nested value) is of an unsupported type.
    ValueError
        If *version* is not a recognised encoding version.
    """
    if version not in _SUPPORTED_VERSIONS:
        raise ValueError(
            f"Unsupported encoding version: {version!r}. "
            f"Supported versions are: {sorted(_SUPPORTED_VERSIONS)}"
        )
    return _encode(value, version)


def decode(data, version=VERSION_2):
    """Decode a JSON-serialisable Python object back to its original form.

    Parameters
    ----------
    data:
        The JSON-decoded object (e.g. the result of ``json.loads``).
    version:
        Encoding version that was used when encoding — ``VERSION_1`` or
        ``VERSION_2``.

    Returns
    -------
    object
        The reconstructed Python value.

    Raises
    ------
    ValueError
        If *version* is not recognised or *data* is structurally invalid.
    """
    if version not in _SUPPORTED_VERSIONS:
        raise ValueError(
            f"Unsupported encoding version: {version!r}. "
            f"Supported versions are: {sorted(_SUPPORTED_VERSIONS)}"
        )
    return _decode(data, version)


def dumps(value, version=VERSION_2):
    """Serialise *value* to a JSON string.

    The string includes a ``__version__`` marker so that :func:`loads` can
    reconstruct the value without the caller needing to track the version
    separately.

    Parameters
    ----------
    value:
        The Python value to serialise (same type restrictions as
        :func:`encode`).
    version:
        Encoding version to use.

    Returns
    -------
    str
        A JSON string suitable for storage or transmission.
    """
    payload = encode(value, version)
    wrapper = {"__version__": version, "data": payload}
    return json.dumps(wrapper)


def loads(text):
    """Deserialise a JSON string produced by :func:`dumps`.

    The encoding version is read from the embedded ``__version__`` marker, so
    the caller does not need to pass it explicitly.

    Parameters
    ----------
    text:
        A JSON string as produced by :func:`dumps`.

    Returns
    -------
    object
        The original Python value.

    Raises
    ------
    ValueError
        If *text* is not valid JSON, is missing the ``__version__`` or
        ``data`` fields, or uses an unsupported encoding version.
    """
    try:
        wrapper = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(wrapper, dict):
        raise ValueError(
            "Expected a JSON object at the top level, "
            f"got {type(wrapper).__name__!r}"
        )
    if "__version__" not in wrapper:
        raise ValueError(
            "JSON payload is missing the required '__version__' marker"
        )
    if "data" not in wrapper:
        raise ValueError(
            "JSON payload is missing the required 'data' field"
        )
    return decode(wrapper["data"], wrapper["__version__"])


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _needs_dict_tag(d):
    """Return ``True`` if *d* cannot be faithfully stored as a plain JSON object.

    A plain JSON object is used when every key is a ``str`` that does not
    collide with an internal tag name.  Any other situation requires the
    ``__dict__`` wrapper.
    """
    for k in d:
        if not isinstance(k, str):
            return True
        if k in _RESERVED_KEYS:
            return True
    return False


def _encode(value, version):
    """Recursive encoder — assumes *version* has already been validated."""
    if value is None:
        return None
    if isinstance(value, bool):
        # Must come before int check because bool is a subclass of int.
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, tuple):
        items = [_encode(item, version) for item in value]
        if version >= VERSION_2:
            return {_TUPLE_TAG: items}
        # VERSION_1: tuples are indistinguishable from lists in the output.
        return items
    if isinstance(value, list):
        return [_encode(item, version) for item in value]
    if isinstance(value, dict):
        if _needs_dict_tag(value):
            return {
                _DICT_TAG: [
                    [_encode(k, version), _encode(v, version)]
                    for k, v in value.items()
                ]
            }
        # All keys are plain, non-reserved strings — use a compact object.
        return {k: _encode(v, version) for k, v in value.items()}
    raise TypeError(
        f"JSON encoding is not supported for objects of type "
        f"{type(value).__name__!r}"
    )


def _decode(data, version):
    """Recursive decoder — assumes *version* has already been validated."""
    if data is None:
        return None
    if isinstance(data, bool):
        return data
    if isinstance(data, int):
        return data
    if isinstance(data, str):
        return data
    if isinstance(data, list):
        # Plain JSON array → Python list in both versions.
        # (In VERSION_1 this also covers what were originally tuples.)
        return [_decode(item, version) for item in data]
    if isinstance(data, dict):
        keys = set(data.keys())

        # Tagged tuple: {"__tuple__": [...]}
        if (
            _TUPLE_TAG in keys
            and len(data) == 1
            and isinstance(data[_TUPLE_TAG], list)
        ):
            return tuple(_decode(item, version) for item in data[_TUPLE_TAG])

        # Tagged dict: {"__dict__": [[key, value], ...]}
        if (
            _DICT_TAG in keys
            and len(data) == 1
            and isinstance(data[_DICT_TAG], list)
        ):
            return {
                _decode(k, version): _decode(v, version)
                for k, v in data[_DICT_TAG]
            }

        # Plain string-keyed JSON object.
        return {k: _decode(v, version) for k, v in data.items()}

    raise ValueError(
        f"Unexpected type {type(data).__name__!r} encountered during "
        "JSON decoding"
    )
