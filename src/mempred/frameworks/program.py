"""Interpret named storage events around model operations, independent of trainer identity."""

from __future__ import annotations

from fnmatch import fnmatchcase

from ..framework_spec import FrameworkSpec
from ..schema import dtype_width, eval_dim_expr, normalize_dtype
from .base import LedgerRuntime


class ProgramRuntime(LedgerRuntime):
    def __init__(self, *args, spec: FrameworkSpec, **kwargs):
        super().__init__(*args, **kwargs)
        self.rules = spec.data["rules"]
        self.unused_temporaries = {(phase, i) for phase, events in self.rules.items()
                                   for i, event in enumerate(events) if event["action"] == "copy_temp"}
        self.live: dict[tuple[str, str], list[int]] = {}
        self.pending = {}
        self.pending_outputs = {}
        self.deferred: set[int] = set()
        self.touched: dict[str, None] = {}

    def _run(self, phase: str, unit: str, *, final_use: bool = True) -> list[int]:
        self.touched[unit] = None
        u = self.units[unit]
        retained = set()

        def key(name):
            return ("" if name.startswith("@") else unit, name)

        def exists(name):
            if name == "main_grad":
                return bool(self.resident_grad_by_unit.get(unit))
            if name == "resident":
                return bool(self.resident_weights.get(unit))
            return key(name) in self.live or key(name) in self.pending

        def read(name, *, reference_only=False):
            if name == "resident":
                ids = self.resident_weights.get(unit)
            elif name == "main_grad":
                ids = self.resident_grad_by_unit.get(unit)
            else:
                ids = self.live.get(key(name))
            if not ids:
                raise ValueError(f"{phase}.{unit}: storage {name} is not live")
            if not reference_only and any(bid in self.pending_outputs for bid in ids):
                raise ValueError(f"{phase}.{unit}: join the collective before consuming {name}")
            return ids

        def releasable(ids):
            held = {i for values in (*self.live.values(), *self.pending.values()) for i in values}
            return [i for i in ids if not self.g.blocks[i].resident
                    and i not in held and i not in retained and i not in self.deferred]

        def drop(name):
            ids = read(name, reference_only=True)
            if name in ("resident", "main_grad"):
                raise ValueError("Cannot release resident storage")
            del self.live[key(name)]
            return releasable(ids)

        grads = self.live.get(key("full_grad"), [])
        env = {
            "weight_bytes": u.compute_bytes(self.p.compute_dtype),
            "local_weight_bytes": u.weight_bytes,
            "compute_shard_bytes": u.shard_elements * dtype_width(self.p.compute_dtype),
            "reduce_bytes": u.reduce_bytes(self.p.reduction_dtype(unit)),
            "reduce_shard_bytes": u.shard_reduce_bytes(self.p.reduction_dtype(unit)),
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
        for index, event in enumerate(self.rules[phase]):
            if not fnmatchcase(unit, event.get("unit", "*")):
                continue
            if "when" in event and not conditions[event["when"]]:
                continue
            if "if_live" in event and not exists(event["if_live"]):
                continue
            if "if_absent" in event and exists(event["if_absent"]):
                continue
            action = event["action"]
            if action in ("allocate", "copy_temp", "cast"):
                dtype = event["dtype"]
                if dtype in ("compute", "weight", "grad", "reduce"):
                    dtype = self.p.reduction_dtype(unit) if dtype == "reduce" else getattr(self.p, dtype + "_dtype")
                dtype = normalize_dtype(dtype)
            name = event.get("name", event.get("target"))
            op = f"{event.get('label', action + '.' + name)}.{unit}"
            if action in ("allocate", "alias", "cast", "clone", "launch"):
                if exists(name) or name in ("full_grad", "resident", "main_grad", "none"):
                    raise ValueError(f"{phase}.{unit}: duplicate or reserved storage {name}")
                if action == "launch":
                    target = read(event["target"])
                    ids = list(dict.fromkeys(read(event["source"]) + target))
                    self.pending[key(name)] = ids
                    self.pending_outputs.update(dict.fromkeys(target, key(name)))
                    self.g.emit(op, module=unit, inputs=ids, external=True)
                elif action in ("cast", "clone"):
                    ids = []
                    for bid in read(event["source"]):
                        block = self.g.blocks[bid]
                        target = block.dtype if action == "clone" else dtype
                        width = dtype_width(block.dtype)
                        if not width or block.nbytes % width:
                            raise ValueError(f"{op}: non-integral element count")
                        if action == "cast" and normalize_dtype(block.dtype) == target:
                            ids.append(bid)
                            self.g.emit(op + ".alias", module=unit, inputs=[bid], external=True)
                        else:
                            count = block.nbytes // width
                            ids.append(self.g.temp(op, count * dtype_width(target), module=unit, inputs=[bid],
                                                   category=block.category, dtype=target, shape=(count,),
                                                   pinned=True, external=True))
                    self.live[key(name)] = ids
                elif action == "alias":
                    self.live[key(name)] = read(event["source"], reference_only=True)
                else:
                    size = eval_dim_expr(event["bytes"], env)
                    if size <= 0:
                        raise ValueError(f"{phase}.{unit}: {name} must have positive size")
                    bid = self.g.temp(op, size, module=unit, category=event["category"], dtype=dtype,
                                      external=True, pinned=True)
                    self.live[key(name)] = [bid]
            elif action == "join":
                if key(name) not in self.pending:
                    raise ValueError(f"{phase}.{unit}: missing collective handle {name}")
                ids = self.pending.pop(key(name))
                for bid in ids:
                    if self.pending_outputs.get(bid) == key(name):
                        del self.pending_outputs[bid]
                self.g.emit(op, module=unit, inputs=ids, free_ids=releasable(ids), external=True)
            elif action == "copy_temp":
                # Evaluate the expression while both operands live. The temporary
                # dies after the consuming copy, before the next framework event.
                def elements(ids):
                    count = 0
                    for bid in ids:
                        block = self.g.blocks[bid]
                        width = dtype_width(block.dtype)
                        if not width or block.nbytes % width:
                            raise ValueError(f"{op}: non-integral element count for {block.name}")
                        count += block.nbytes // width
                    return count

                src, dst = read(event["source"]), read(event["target"])
                numel = elements(src)
                if not numel or numel != elements(dst):
                    raise ValueError(f"{op}: copy_temp needs equal element counts, no broadcasting")
                temp = self.g.temp(op, numel * dtype_width(dtype), module=unit, inputs=src,
                                   shape=(numel,), category="workspace", dtype=dtype,
                                   external=True, pinned=True, note=event["site"])
                self.g.emit(op + ".copy", module=unit, inputs=[temp, *dst], free_ids=[temp],
                            external=True, note=event["site"])
                block = self.g.blocks[temp]
                for eid in (block.born_event, block.last_event):
                    self.g.backend.record(f"{op} ({event['site']})", eid, block.nbytes, 0,
                                          "copy_temp held through the consuming copy", site=event["site"])
                self.unused_temporaries.discard((phase, index))
            elif action == "bind":
                if binding is not None:
                    raise ValueError(f"{phase}.{unit}: multiple weight bindings")
                binding = name
            elif action == "release":
                if event.get("until") == "final_callback":
                    self.deferred.update(b for b in read(name, reference_only=True) if not self.g.blocks[b].resident)
                elif event.get("until") == "phase_end":
                    retained.update(b for b in read(name, reference_only=True) if not self.g.blocks[b].resident)
                self.g.emit(op, module=unit, free_ids=drop(name), external=True)
            elif action == "publish":
                # Hand ownership to the optimizer, or accumulate into a pre-existing gradient.
                ids = read(name)
                if sum(self.g.blocks[i].nbytes for i in ids) != u.grad_bytes:
                    raise ValueError(f"{phase}.{unit}: {name} does not match the local gradient capacity")
                owned = drop(name)
                if len(owned) != len(ids):
                    raise ValueError(f"{phase}.{unit}: publish requires exclusive ownership of {name}")
                previous = self.accum_grads.get(unit)
                if previous is None and not self.rs.separate_param_grad_copy:
                    previous = self.resident_grad_by_unit.get(unit)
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

        if retained:
            live = {bid for ids in (*self.live.values(), *self.pending.values()) for bid in ids}
            self.g.emit("phase.drop_references", module=unit, inputs=sorted(retained),
                        free_ids=sorted(retained - live - self.deferred), external=True)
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
        if phase == "before_optimizer" and self.pending:
            raise ValueError(f"Unfinished collective before optimizer: {list(self.pending)}")
        if phase == "final_callback" and self.deferred:
            live = {bid for ids in (*self.live.values(), *self.pending.values()) for bid in ids}
            self.g.emit("callback.drop_references", inputs=sorted(self.deferred),
                        free_ids=sorted(self.deferred - live), external=True)
            self.deferred.clear()

    def finish_step(self):
        if self.pending:
            raise ValueError(f"Unfinished collective at end of step: {list(self.pending)}")
        if self.deferred:
            raise ValueError("Missing final callback for retained storage")
        if self.live:
            raise ValueError(f"Unreleased framework storage at end of step: {list(self.live)}")
        self.touched.clear()
