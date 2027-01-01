"""Regression tests for warm lookup and shallow-clone resource lifetime."""
import gc
import unittest
import weakref

from backend.memory.placement.loaded_owner import bind_patcher, find_loaded_record, shares_parent_pins


class Patcher:
    def __init__(self, parent=None, *, shared=True):
        self.parent = parent
        self.model = parent.model if parent is not None else object()
        for name, factory in (("pinned", set), ("pinned_quantized_sources", dict),
                              ("projection_pins", object)):
            setattr(self, name, getattr(parent, name) if parent is not None and shared else factory())


class Record:
    def __init__(self, model):
        self._patcher_finalizer = None
        self._resident_state = "warm"
        self._set_model(model)

    def _set_model(self, model):
        bind_patcher(self, model)

    @property
    def model(self):
        return self._model()


class LongSessionOwnershipTests(unittest.TestCase):
    def test_warm_lookups_do_not_create_records_or_finalizers(self):
        root = Patcher()
        child = Patcher(root)
        record = Record(child)
        finalizer = record._patcher_finalizer
        for _ in range(10000):
            self.assertIs(find_loaded_record([record], child), record)
            self.assertIsNone(find_loaded_record([record], root))
        self.assertIs(record._patcher_finalizer, finalizer)

    def test_abandoned_record_can_die_while_patcher_remains_live(self):
        root = Patcher()
        child = Patcher(root)
        refs = []
        for _ in range(1000):
            record = Record(child)
            refs.append(weakref.ref(record))
        del record
        gc.collect()
        self.assertTrue(all(r() is None for r in refs))
        self.assertIs(child.parent, root)

    def test_clone_death_rebinds_and_invalidates_resident_stamp(self):
        root = Patcher()
        child = Patcher(root)
        grandchild = Patcher(child)
        record = Record(grandchild)
        del grandchild
        gc.collect()
        self.assertIs(record.model, child)
        self.assertIsNone(record._resident_state)
        record._resident_state = "warm again"
        del child
        gc.collect()
        self.assertIs(record.model, root)
        self.assertIsNone(record._resident_state)
        self.assertIsNone(record._patcher_finalizer)

    def test_shared_registration_owner_survives_clone_churn(self):
        root = Patcher()
        root.pinned.add("weight")
        for _ in range(1000):
            child = Patcher(root)
            self.assertTrue(shares_parent_pins(child))
            del child
        self.assertEqual(root.pinned, {"weight"})
        self.assertFalse(shares_parent_pins(root))
        self.assertFalse(shares_parent_pins(Patcher(root, shared=False)))


if __name__ == "__main__":
    unittest.main()
