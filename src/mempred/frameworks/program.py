"""Interpret named storage events around model operations, independent of trainer identity."""

from __future__ import annotations

from fnmatch import fnmatchcase

from ..framework_spec import FrameworkSpec
from ..schema import dtype_width, eval_dim_expr
from .base import LedgerRuntime


class ProgramRuntime(LedgerRuntime):
    def __init__(self, *args, spec: FrameworkSpec, **kwargs):
        super().__init__(*args, **kwargs)
        self.rules = spec.data["rules"]
        self.live: dict[tuple[str, str], list[int]] = {}
        self.touched: dict[str, None] = {}

    def _run(self, phase: str, unit: str, *, final_use: bool = True) -> list[int]:
        self.touched[unit] = None
        u = self.units[unit]

        def key(name):
            return ("" if name.startswith("@") else unit, name)

        def read(name):
            if name == "resident":
                ids = self.resident_weights.get(unit)
            else:
                ids = self.live.get(key(name))
            if not ids:
                raise ValueError(f"{phase}.{unit}: storage {name} is not live")
            return ids

        def drop(name):
            ids = read(name)
            if name == "resident":
                raise ValueError("Cannot release resident weights")
            del self.live[key(name)]
            return [bid for bid in ids if not self.g.blocks[bid].resident
                    and not any(bid in other for other in self.live.values())]

        grads = self.live.get(key("full_grad"), [])
        env = {
            "weight_bytes": u.compute_bytes(self.p.compute_dtype),
            "local_weight_bytes": u.weight_bytes,
            "compute_shard_bytes": u.shard_elements * dtype_width(self.p.compute_dtype),
            "reduce_bytes": u.reduce_bytes(self.p.reduce_dtype),
            "reduce_shard_bytes": u.shard_reduce_bytes(self.p.reduce_dtype),
            "grad_shard_bytes": u.grad_bytes,
            "full_grad_bytes": sum(self.g.blocks[i].nbytes for i in grads),
            "world_size": self.p.world_size, "fsdp_size": self.p.fsdp_size,
            "step": self.g.step, "microbatch": self.g.microbatch,
        }
        conditions = {
            "has_grad": bool(grads), "no_grad": not grads, "final_use": final_use,
            "reused": not final_use, "first_micro": self.g.microbatch == 1,
            "last_micro": self.last_micro,
        }
        binding = None
        for event in self.rules[phase]:
            if not fnmatchcase(unit, event.get("unit", "*")):
                continue
            if "when" in event and not conditions[event["when"]]:
                continue
            if "if_live" in event and key(event["if_live"]) not in self.live:
                continue
            if "if_absent" in event and key(event["if_absent"]) in self.live:
                continue
            action = event["action"]
            name = event.get("name", event.get("target"))
            op = f"{event.get('label', action + '.' + name)}.{unit}"
            if action in ("allocate", "alias"):
                if key(name) in self.live or name in ("full_grad", "resident", "none"):
                    raise ValueError(f"{phase}.{unit}: duplicate or reserved storage {name}")
                if action == "alias":
                    self.live[key(name)] = read(event["source"])
                else:
                    size = eval_dim_expr(event["bytes"], env)
                    if size <= 0:
                        raise ValueError(f"{phase}.{unit}: {name} must have positive size")
                    dtype = event["dtype"]
                    if dtype in ("compute", "weight", "grad", "reduce"):
                        dtype = getattr(self.p, dtype + "_dtype")
                    bid = self.g.temp(op, size, module=unit, category=event["category"], dtype=dtype,
                                      external=True, pinned=True)
                    self.live[key(name)] = [bid]
            elif action == "bind":
                if binding is not None:
                    raise ValueError(f"{phase}.{unit}: multiple weight bindings")
                binding = name
            elif action == "release":
                self.g.emit(op, module=unit, free_ids=drop(name), external=True)
            elif action == "publish":
                # Hand ownership to the optimizer, or accumulate into a pre-existing gradient.
                ids = read(name)
                if sum(self.g.blocks[i].nbytes for i in ids) != u.grad_bytes:
                    raise ValueError(f"{phase}.{unit}: {name} does not match the local gradient capacity")
                owned = drop(name)
                if len(owned) != len(ids):
                    raise ValueError(f"{phase}.{unit}: publish requires exclusive ownership of {name}")
                previous = self.accum_grads.get(unit) or self.resident_grad_by_unit.get(unit)
                if previous:
                    self.g.emit(op, module=unit, inputs=previous + ids, free_ids=ids, external=True)
                else:
                    self.accum_grads[unit] = ids
                    self.g.emit(op, module=unit, inputs=ids, external=True)
            else:  # copy or wait: the named storage must already exist
                inputs = read(name)
                if action == "copy":
                    inputs = read(event["source"]) + inputs
                self.g.emit(op, module=unit, inputs=inputs, external=True)

        if phase in ("pre_forward", "pre_backward"):
            if binding is None:
                raise ValueError(f"{phase}.{unit}: explicitly bind weights or 'none'")
            return [] if binding == "none" else read(binding)
        return []

    def unshard(self, uname, *, prefetch):
        self._run("prefetch_" + self.g.phase, uname)
        return [], []

    def pre_forward(self, uname, *, prefetched=None):
        return self._run("pre_forward", uname), []

    def post_forward(self, uname, *, is_loss=False):
        self._run("post_forward", uname)

    def pre_backward(self, uname, *, prefetched=None):
        return self._run("pre_backward", uname), []

    def post_backward(self, uname, full_grad_ids, *, hold_async_reduce=True, final_use=True):
        if full_grad_ids:
            if (uname, "full_grad") in self.live:
                raise ValueError(f"{uname}: previous full_grad not consumed")
            self.live[uname, "full_grad"] = full_grad_ids
        self._run("post_backward", uname, final_use=final_use)

    def boundary(self, phase: str):
        for unit in self.touched:
            self._run(phase, unit)

    def finish_step(self):
        if self.live:
            raise ValueError(f"Unreleased framework storage at end of step: {list(self.live)}")
        self.touched.clear()
