"""WEBNG's restart plugin: before an iteration is propagated, each segment is given its parent's final state from
west.h5. Changed in one respect: the parents' states are read in one piece instead of one row at a time.

Adapted from WEBNG (https://github.com/RuleWorld/webng), MIT licence, Copyright (c) 2019-2026 James R. Faeder; the
licence text is in THIRD_PARTY_NOTICES.md at the top of this repository."""


class RestartDriver:
    def __init__(self, sim_manager, plugin_config):
        if not sim_manager.work_manager.is_master:
            return
        self.sim_manager = sim_manager
        self.data_manager = sim_manager.data_manager
        self.priority = plugin_config.get("priority", 0)
        sim_manager.register_callback(sim_manager.pre_propagation, self.pre_propagation, self.priority)

    def pre_propagation(self):
        n_iter = self.sim_manager.n_iter
        if n_iter == 1:
            return
        segments = list(self.sim_manager.incomplete_segments.values())
        with self.data_manager.lock:
            states = self.data_manager.get_iter_group(n_iter - 1)["auxdata/final_state"][:]
        for segment in segments:
            segment.data["restart_state"] = states[segment.parent_id]
