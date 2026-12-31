"""Without torch (the browser), the shared modules still import it at load time and use it only inside methods that
web.py replaces: a stand-in module satisfies those imports. With torch installed this does nothing."""
import importlib.util, sys, types


def stub():
    if "torch" in sys.modules or importlib.util.find_spec("torch") is not None: return
    t = types.ModuleType("torch"); t.no_grad = lambda: (lambda f: f); t.__notorch__ = True
    nn, u, fu = (types.ModuleType(n) for n in ("torch.nn", "torch.nn.utils", "torch.nn.utils.fusion")); fu.fuse_conv_bn_eval = None
    t.nn, nn.utils, u.fusion = nn, u, fu
    sys.modules.update({"torch": t, "torch.nn": nn, "torch.nn.utils": u, "torch.nn.utils.fusion": fu})
