"""Records the time at each stage of every iteration (timing.log), so the iteration can be split into parts."""
import time


class TimingDriver:
    def __init__(self, sim_manager, plugin_config):
        if not sim_manager.work_manager.is_master:
            return
        self.sim_manager = sim_manager
        for name in ("prepare_iteration", "pre_propagation", "post_propagation", "pre_we", "post_we", "prepare_new_iteration", "finalize_iteration"):
            sim_manager.register_callback(getattr(sim_manager, name), self._stamp(name), 1000)

    def _stamp(self, name):
        def f():
            with open("timing.log", "a") as fh:
                fh.write("%d %s %.6f\n" % (self.sim_manager.n_iter, name, time.time()))
        f.__name__ = "stamp_" + name
        return f
