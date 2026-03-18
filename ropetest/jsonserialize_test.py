"""Tests for rope.base.oi.serialize and the ScopeInfo JSON interface."""

import json
import pickle
import unittest

from rope.base.oi import serialize
from rope.base.oi.memorydb import ScopeInfo


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rt2(value):
    """VERSION_2 encode → decode round-trip."""
    return serialize.decode(serialize.encode(value, serialize.VERSION_2), serialize.VERSION_2)


def _rt1(value):
    """VERSION_1 encode → decode round-trip."""
    return serialize.decode(serialize.encode(value, serialize.VERSION_1), serialize.VERSION_1)


# ---------------------------------------------------------------------------
# VERSION_2 round-trip tests (full type fidelity)
# ---------------------------------------------------------------------------


class TestVersion2RoundTrip(unittest.TestCase):
    """VERSION_2 preserves all supported Python types through a round-trip."""

    # --- scalars ---

    def test_none(self):
        self.assertIsNone(_rt2(None))

    def test_bool_true(self):
        result = _rt2(True)
        self.assertIs(True, result)

    def test_bool_false(self):
        result = _rt2(False)
        self.assertIs(False, result)

    def test_bool_is_not_int(self):
        """bool must survive as bool, not as plain int."""
        self.assertIsInstance(_rt2(True), bool)
        self.assertIsInstance(_rt2(False), bool)

    def test_integer_zero(self):
        self.assertEqual(0, _rt2(0))

    def test_integer_positive(self):
        self.assertEqual(42, _rt2(42))

    def test_integer_negative(self):
        self.assertEqual(-7, _rt2(-7))

    def test_string_empty(self):
        self.assertEqual("", _rt2(""))

    def test_string_nonempty(self):
        self.assertEqual("hello", _rt2("hello"))

    # --- lists ---

    def test_empty_list(self):
        result = _rt2([])
        self.assertIsInstance(result, list)
        self.assertEqual([], result)

    def test_list(self):
        result = _rt2([1, "a", None])
        self.assertIsInstance(result, list)
        self.assertEqual([1, "a", None], result)

    def test_nested_list(self):
        result = _rt2([[1, 2], [3, 4]])
        self.assertEqual([[1, 2], [3, 4]], result)

    # --- tuples ---

    def test_empty_tuple(self):
        result = _rt2(())
        self.assertIsInstance(result, tuple)
        self.assertEqual((), result)

    def test_singleton_tuple(self):
        result = _rt2(("none",))
        self.assertIsInstance(result, tuple)
        self.assertEqual(("none",), result)

    def test_tuple(self):
        result = _rt2(("builtin", "str"))
        self.assertIsInstance(result, tuple)
        self.assertEqual(("builtin", "str"), result)

    def test_tuple_not_list(self):
        """The decoded value must be a tuple, not a list."""
        self.assertIsInstance(_rt2(("a", "b")), tuple)

    def test_list_not_tuple(self):
        """The decoded value must be a list, not a tuple."""
        self.assertIsInstance(_rt2(["a", "b"]), list)

    def test_nested_tuple_in_tuple(self):
        value = ("defined", "/some/path", "MyClass")
        self.assertEqual(value, _rt2(value))
        self.assertIsInstance(_rt2(value), tuple)

    def test_tuple_containing_list(self):
        value = ("outer", [1, 2, 3])
        result = _rt2(value)
        self.assertIsInstance(result, tuple)
        self.assertIsInstance(result[1], list)
        self.assertEqual(value, result)

    def test_list_containing_tuple(self):
        value = [("a", "b"), ("c", "d")]
        result = _rt2(value)
        self.assertIsInstance(result, list)
        for item in result:
            self.assertIsInstance(item, tuple)
        self.assertEqual(value, result)

    # --- dicts with string keys ---

    def test_empty_dict(self):
        self.assertEqual({}, _rt2({}))

    def test_dict_string_keys(self):
        value = {"foo": 1, "bar": "baz"}
        self.assertEqual(value, _rt2(value))

    def test_dict_string_keys_tuple_values(self):
        value = {"x": ("builtin", "int"), "y": ("none",)}
        result = _rt2(value)
        self.assertEqual(value, result)
        for v in result.values():
            self.assertIsInstance(v, tuple)

    # --- dicts with non-string keys ---

    def test_dict_tuple_key(self):
        value = {("builtin", "str"): ("none",)}
        result = _rt2(value)
        self.assertEqual(value, result)
        for k in result:
            self.assertIsInstance(k, tuple)

    def test_dict_multiple_tuple_keys(self):
        value = {
            ("builtin", "str"): ("none",),
            ("defined", "/f.py"): ("unknown",),
        }
        result = _rt2(value)
        self.assertEqual(value, result)

    def test_dict_integer_key(self):
        value = {0: "zero", 1: "one"}
        result = _rt2(value)
        self.assertEqual(value, result)
        for k in result:
            self.assertIsInstance(k, int)

    def test_dict_none_key(self):
        value = {None: "null_key"}
        result = _rt2(value)
        self.assertEqual(value, result)
        self.assertIn(None, result)

    def test_dict_mixed_key_types(self):
        value = {"str_key": 1, (1, 2): "tuple_key", None: "none_key"}
        result = _rt2(value)
        self.assertEqual(value, result)

    # --- reserved string keys (must not be misread as internal tags) ---

    def test_dict_with_tuple_tag_key(self):
        value = {"__tuple__": "some_value"}
        result = _rt2(value)
        self.assertEqual(value, result)
        self.assertIn("__tuple__", result)

    def test_dict_with_dict_tag_key(self):
        value = {"__dict__": "some_value"}
        result = _rt2(value)
        self.assertEqual(value, result)
        self.assertIn("__dict__", result)

    def test_dict_with_reserved_key_and_other_keys(self):
        value = {"__tuple__": 1, "normal": 2}
        result = _rt2(value)
        self.assertEqual(value, result)

    # --- nested / real-world structures ---

    def test_scope_info_call_info_structure(self):
        """Mimic a ScopeInfo.call_info dict: tuple keys, tuple values."""
        value = {
            ("builtin", "str"): ("none",),
            ("builtin", "int"): ("builtin", "str"),
            ("unknown",): ("defined", "/proj/module.py", "MyClass"),
        }
        self.assertEqual(value, _rt2(value))

    def test_full_scope_info_state(self):
        """Mimic the (call_info, per_name) tuple stored by ScopeInfo."""
        call_info = {("builtin", "str"): ("none",)}
        per_name = {"result": ("builtin", "int"), "self": ("unknown",)}
        state = (call_info, per_name)
        result = _rt2(state)
        self.assertIsInstance(result, tuple)
        self.assertEqual(state, result)


# ---------------------------------------------------------------------------
# VERSION_1 round-trip tests (tuples become lists)
# ---------------------------------------------------------------------------


class TestVersion1RoundTrip(unittest.TestCase):
    """VERSION_1 loses the tuple/list distinction; everything else is intact."""

    def test_none(self):
        self.assertIsNone(_rt1(None))

    def test_bool(self):
        self.assertIs(True, _rt1(True))

    def test_integer(self):
        self.assertEqual(7, _rt1(7))

    def test_string(self):
        self.assertEqual("hello", _rt1("hello"))

    def test_list_survives(self):
        result = _rt1([1, 2, 3])
        self.assertIsInstance(result, list)
        self.assertEqual([1, 2, 3], result)

    def test_tuple_becomes_list(self):
        """In VERSION_1, tuples decode as lists — the distinction is lost."""
        result = _rt1(("a", "b"))
        self.assertIsInstance(result, list)
        self.assertEqual(["a", "b"], result)

    def test_dict_string_keys(self):
        value = {"x": 1, "y": 2}
        self.assertEqual(value, _rt1(value))

    def test_dict_integer_key_survives(self):
        """Non-string keys are tagged in both versions."""
        value = {1: "one"}
        result = _rt1(value)
        self.assertEqual(value, result)
        for k in result:
            self.assertIsInstance(k, int)

    def test_dict_none_key_survives(self):
        value = {None: "null"}
        result = _rt1(value)
        self.assertEqual(value, result)


# ---------------------------------------------------------------------------
# dumps / loads integration tests
# ---------------------------------------------------------------------------


class TestDumpsLoads(unittest.TestCase):

    def _roundtrip(self, value, version=serialize.VERSION_2):
        return serialize.loads(serialize.dumps(value, version))

    def test_simple_string(self):
        self.assertEqual("hello", self._roundtrip("hello"))

    def test_complex_structure(self):
        """Simulate encoding a full ScopeInfo pickle state."""
        call_info = {("builtin", "str"): ("none",)}
        per_name = {"x": ("builtin", "int"), "y": ("unknown",)}
        value = (call_info, per_name)
        result = self._roundtrip(value)
        self.assertEqual(value, result)

    def test_version_1_embeds_version_marker(self):
        text = serialize.dumps(("a",), serialize.VERSION_1)
        wrapper = json.loads(text)
        self.assertEqual(serialize.VERSION_1, wrapper["__version__"])

    def test_version_2_embeds_version_marker(self):
        text = serialize.dumps(("a",), serialize.VERSION_2)
        wrapper = json.loads(text)
        self.assertEqual(serialize.VERSION_2, wrapper["__version__"])

    def test_version_1_tuple_is_json_array(self):
        """In VERSION_1, a tuple must appear as a plain JSON array."""
        text = serialize.dumps(("a", "b"), serialize.VERSION_1)
        wrapper = json.loads(text)
        self.assertIsInstance(wrapper["data"], list)

    def test_version_2_tuple_is_tagged_object(self):
        """In VERSION_2, a tuple must appear as a tagged JSON object."""
        text = serialize.dumps(("a", "b"), serialize.VERSION_2)
        wrapper = json.loads(text)
        self.assertIsInstance(wrapper["data"], dict)
        self.assertIn("__tuple__", wrapper["data"])

    def test_none_value(self):
        self.assertIsNone(self._roundtrip(None))

    def test_empty_dict(self):
        self.assertEqual({}, self._roundtrip({}))

    def test_version_1_roundtrip_via_dumps_loads(self):
        text = serialize.dumps([1, 2, 3], serialize.VERSION_1)
        result = serialize.loads(text)
        self.assertEqual([1, 2, 3], result)


# ---------------------------------------------------------------------------
# Error-handling tests
# ---------------------------------------------------------------------------


class TestErrorHandling(unittest.TestCase):

    # --- encode ---

    def test_encode_unsupported_type_raises_typeerror(self):
        with self.assertRaises(TypeError) as ctx:
            serialize.encode(object())
        self.assertIn("object", str(ctx.exception))

    def test_encode_set_raises_typeerror(self):
        with self.assertRaises(TypeError):
            serialize.encode({1, 2, 3})

    def test_encode_bytes_raises_typeerror(self):
        with self.assertRaises(TypeError):
            serialize.encode(b"bytes")

    def test_encode_nested_unsupported_type_raises_typeerror(self):
        with self.assertRaises(TypeError):
            serialize.encode({"key": object()})

    def test_encode_invalid_version_raises_valueerror(self):
        with self.assertRaises(ValueError) as ctx:
            serialize.encode("hello", version=99)
        self.assertIn("99", str(ctx.exception))

    # --- decode ---

    def test_decode_invalid_version_raises_valueerror(self):
        with self.assertRaises(ValueError) as ctx:
            serialize.decode("hello", version=99)
        self.assertIn("99", str(ctx.exception))

    # --- loads ---

    def test_loads_invalid_json_raises_valueerror(self):
        with self.assertRaises(ValueError) as ctx:
            serialize.loads("not json {{{")
        self.assertIn("Invalid JSON", str(ctx.exception))

    def test_loads_non_object_json_raises_valueerror(self):
        with self.assertRaises(ValueError) as ctx:
            serialize.loads(json.dumps([1, 2, 3]))
        self.assertIn("JSON object", str(ctx.exception))

    def test_loads_missing_version_raises_valueerror(self):
        with self.assertRaises(ValueError) as ctx:
            serialize.loads(json.dumps({"data": []}))
        self.assertIn("__version__", str(ctx.exception))

    def test_loads_missing_data_raises_valueerror(self):
        with self.assertRaises(ValueError) as ctx:
            serialize.loads(json.dumps({"__version__": 2}))
        self.assertIn("data", str(ctx.exception))

    def test_loads_unknown_version_raises_valueerror(self):
        with self.assertRaises(ValueError):
            serialize.loads(json.dumps({"__version__": 999, "data": []}))

    def test_encode_float_raises_typeerror(self):
        """Floats are not in the supported type list."""
        with self.assertRaises(TypeError):
            serialize.encode(3.14)


# ---------------------------------------------------------------------------
# ScopeInfo JSON serialisation tests
# ---------------------------------------------------------------------------


class TestScopeInfoJSON(unittest.TestCase):

    def test_empty_scope_info_roundtrip(self):
        scope = ScopeInfo()
        restored = ScopeInfo.from_json(scope.to_json())
        self.assertEqual({}, restored.call_info)
        self.assertEqual({}, restored.per_name)

    def test_per_name_roundtrip(self):
        scope = ScopeInfo()
        scope.save_per_name("x", ("builtin", "int"))
        scope.save_per_name("y", ("none",))
        restored = ScopeInfo.from_json(scope.to_json())
        self.assertEqual(("builtin", "int"), restored.get_per_name("x"))
        self.assertEqual(("none",), restored.get_per_name("y"))
        self.assertIsNone(restored.get_per_name("z"))

    def test_call_info_roundtrip(self):
        scope = ScopeInfo()
        scope.add_call(("builtin", "str"), ("none",))
        scope.add_call(("unknown",), ("builtin", "int"))
        restored = ScopeInfo.from_json(scope.to_json())
        self.assertEqual(("none",), restored.get_returned(("builtin", "str")))
        self.assertEqual(("builtin", "int"), restored.get_returned(("unknown",)))

    def test_call_info_keys_are_tuples_after_roundtrip(self):
        """Tuple keys in call_info must remain tuples after JSON round-trip."""
        scope = ScopeInfo()
        scope.add_call(("builtin", "str"), ("none",))
        restored = ScopeInfo.from_json(scope.to_json())
        for k in restored.call_info:
            self.assertIsInstance(k, tuple)

    def test_call_info_values_are_tuples_after_roundtrip(self):
        """Tuple values in call_info must remain tuples after JSON round-trip."""
        scope = ScopeInfo()
        scope.add_call(("builtin", "str"), ("none",))
        restored = ScopeInfo.from_json(scope.to_json())
        for v in restored.call_info.values():
            self.assertIsInstance(v, tuple)

    def test_per_name_values_are_tuples_after_roundtrip(self):
        """Tuple values in per_name must remain tuples after JSON round-trip."""
        scope = ScopeInfo()
        scope.save_per_name("result", ("builtin", "str"))
        restored = ScopeInfo.from_json(scope.to_json())
        self.assertIsInstance(restored.per_name["result"], tuple)

    def test_to_json_returns_string(self):
        self.assertIsInstance(ScopeInfo().to_json(), str)

    def test_to_json_is_valid_json(self):
        scope = ScopeInfo()
        scope.save_per_name("x", ("builtin", "str"))
        json.loads(scope.to_json())  # must not raise

    def test_multiple_calls_and_names(self):
        scope = ScopeInfo()
        scope.add_call(("builtin", "str"), ("none",))
        scope.add_call(("defined", "/proj/mod.py", "Cls"), ("builtin", "int"))
        scope.save_per_name("self", ("unknown",))
        scope.save_per_name("result", ("builtin", "str"))
        restored = ScopeInfo.from_json(scope.to_json())
        self.assertEqual(scope.call_info, restored.call_info)
        self.assertEqual(scope.per_name, restored.per_name)

    # --- get_call_infos interface compatibility ---

    def test_get_call_infos_after_json_roundtrip(self):
        scope = ScopeInfo()
        scope.add_call(("builtin", "str"), ("none",))
        restored = ScopeInfo.from_json(scope.to_json())
        infos = list(restored.get_call_infos())
        self.assertEqual(1, len(infos))
        self.assertEqual(("builtin", "str"), infos[0].get_parameters())
        self.assertEqual(("none",), infos[0].get_returned())

    # ------------------------------------------------------------------
    # Backward compatibility: pickle must still work
    # ------------------------------------------------------------------

    def test_pickle_roundtrip_still_works(self):
        """Pickled ScopeInfo objects from older saves must still load."""
        scope = ScopeInfo()
        scope.save_per_name("name", ("builtin", "str"))
        scope.add_call(("builtin", "int"), ("none",))
        restored = pickle.loads(pickle.dumps(scope))
        self.assertEqual(("builtin", "str"), restored.get_per_name("name"))
        self.assertEqual(("none",), restored.get_returned(("builtin", "int")))

    def test_pickle_and_json_produce_same_call_info(self):
        """pickle and JSON round-trips must yield equivalent call_info."""
        scope = ScopeInfo()
        scope.add_call(("builtin", "int"), ("none",))
        scope.save_per_name("result", ("builtin", "str"))
        via_pickle = pickle.loads(pickle.dumps(scope))
        via_json = ScopeInfo.from_json(scope.to_json())
        self.assertEqual(via_pickle.call_info, via_json.call_info)
        self.assertEqual(via_pickle.per_name, via_json.per_name)

    def test_legacy_pickle_state_loads_correctly(self):
        """Simulate loading a ScopeInfo pickled by an older rope version.

        Older versions used __getstate__/__setstate__ with a 2-tuple of plain
        dicts.  The new code must still handle this format.
        """
        # Construct the raw pickle state as the old code produced it.
        call_info = {("builtin", "str"): ("none",)}
        per_name = {"x": ("builtin", "int")}
        legacy_state = (call_info, per_name)

        scope = ScopeInfo.__new__(ScopeInfo)
        scope.__setstate__(legacy_state)

        self.assertEqual(("none",), scope.get_returned(("builtin", "str")))
        self.assertEqual(("builtin", "int"), scope.get_per_name("x"))


if __name__ == "__main__":
    unittest.main()
