"""Collective launch order and cast staging shared by bucketed runtimes."""
from .base import LedgerRuntime
from ..schema import dtype_width


class BucketRuntime(LedgerRuntime):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.buckets = [b for b in self.ledger.storage_layouts if b["kind"] == "gradient_bucket"]
        self.ready_units = set()
        self.in_flight = {}
        self.next_bucket = 0

    def _launch_ready(self, flush=False):
        if self.p.dp_replicas * self.p.fsdp_size == 1:
            return
        # Issue collectives in bucket order, even when a later bucket is ready first.
        while self.next_bucket < len(self.buckets):
            b = self.buckets[self.next_bucket]
            units = {part["unit"] for part in b["spans"]}
            if not units <= self.ready_units:
                if flush:
                    raise ValueError(f"{b['name']}: missing gradient producers {sorted(units - self.ready_units)}")
                return
            dtypes = {self.p.reduction_dtype(u) for u in units}
            if len(dtypes) != 1:
                raise ValueError("Mixed reduction dtypes in one gradient bucket")
            dtype = dtypes.pop()
            name = b["name"]
            ids = [self.resident_grad_bufs[s["name"] + ".grad_buf"] for s in b["spans"]]
            if name + ".padding" in self.resident_grad_bufs:
                ids.append(self.resident_grad_bufs[name + ".padding"])
            staging = []
            if dtype != (self.p.main_grad_dtype or self.p.grad_dtype):
                staging.append(self.g.temp("dp.cast." + name, b["padded_elements"] * dtype_width(dtype),
                                           module=name, inputs=ids, category="comm_buffer",
                                           dtype=dtype, external=True, pinned=True))
            collective = "reduce_scatter" if b["shards"] > 1 else "all_reduce"
            self.g.emit(f"dp.{collective}.launch.{name}", module=name, inputs=staging or ids, external=True)
            self.in_flight[name] = (ids, staging)
            self.next_bucket += 1
            if not self.p.overlap_grad_reduce:
                self._finish_bucket(name)

    def _finish_bucket(self, name):
        ids, staging = self.in_flight.pop(name)
        self.g.emit("dp.wait." + name, module=name, inputs=staging or ids, external=True)
        if staging:
            self.g.emit("dp.copy_back." + name, module=name, inputs=staging + ids, free_ids=staging, external=True)

    def _drain_buckets(self):
        self._launch_ready(flush=True)
        for name in list(self.in_flight):
            self._finish_bucket(name)
        self.ready_units.clear()
        self.next_bucket = 0
